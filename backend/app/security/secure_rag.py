"""Permission-aware retrieval, secure LangGraph RAG, and authorized document operations (Phase 6)."""

from __future__ import annotations

import contextvars
import hashlib
import json
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.agentic.config import AgenticConfig
from app.agentic.service import AgenticRAGService
from app.agentic.state import AgenticRAGResult, VerificationStatus, WorkflowStatus
from app.embeddings.embedder import LocalEmbedder
from app.generation.langchain_ollama import LocalOllamaChatModel
from app.generation.ollama_client import OllamaClient, OllamaError
from app.generation.prompts import (
    INSUFFICIENT_EVIDENCE_REPLY,
    Citation,
    build_context_and_citations,
    build_messages,
    classify_abstention,
    extract_citations,
)
from app.retrieval.bm25_search import BM25ChunkRecord, BM25Index
from app.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from app.retrieval.hybrid_retriever import HybridRetrievalConfig, HybridRetrievalOutput, RetrievalDiagnostics
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_search import SearchResult
from app.security.context import Permission, SecurityContext
from app.security.exceptions import AuthorizationError, ResourceAccessDeniedError
from app.security.repository import (
    AuthorizedResource,
    SecurityRepository,
    acl_cache_fingerprint,
    rls_transaction,
)
from app.storage.pgvector_store import PgVectorStore, _format_vector_literal

_ACTIVE_SECURITY_CONTEXT: contextvars.ContextVar[SecurityContext | None] = contextvars.ContextVar(
    "active_security_context", default=None
)


def _secure_thread_key(ctx: SecurityContext, retrieval_profile: str, thread_id: str) -> str:
    payload = json.dumps(
        [ctx.tenant_id, ctx.user_id, retrieval_profile, thread_id],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SecureHybridRetriever:
    """ACL- and RLS-enforced hybrid retriever (dense, BM25, RRF, cross-encoder).

    Unauthorized documents NEVER enter:
    - dense top-k results (filtered in SQL + PostgreSQL RLS via `rls_transaction`),
    - BM25 index (built strictly from authorized document IDs & cached by ACL fingerprint),
    - RRF fusion, or
    - cross-encoder reranking.
    """

    def __init__(
        self,
        store: PgVectorStore,
        embedder: LocalEmbedder,
        security_repo: SecurityRepository,
        *,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.security_repo = security_repo
        self._reranker = reranker
        self._bm25_cache: dict[tuple[str, str, str, str], tuple[int, BM25Index]] = {}
        self._lock = threading.Lock()

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            with self._lock:
                if self._reranker is None:
                    self._reranker = CrossEncoderReranker(
                        offline_mode=self.embedder.offline_mode
                    )
        return self._reranker

    def _load_authorized_bm25_index(
        self,
        ctx: SecurityContext,
        authorized_versions: frozenset[AuthorizedResource],
        acl_fp: str,
        *,
        retrieval_profile: str,
    ) -> tuple[BM25Index, bool, int]:
        ns = self.store.get_corpus_namespace()
        rev = self.store.get_corpus_revision(
            tenant_id=ctx.tenant_id, retrieval_profile=retrieval_profile
        )
        key = (ns, ctx.tenant_id, retrieval_profile, acl_fp)
        with self._lock:
            cached = self._bm25_cache.get(key)
            if cached is not None and cached[0] == rev:
                return cached[1], True, rev

        doc_ids = [d for d, _v in sorted(authorized_versions)]
        doc_vers = [v for _d, v in sorted(authorized_versions)]
        with rls_transaction(self.store._conn, ctx) as cur:
            cur.execute(
                """
                SELECT
                    c.chunk_id,
                    c.document_id::text,
                    c.document_name,
                    c.document_version,
                    c.tenant_id,
                    c.page_number,
                    c.text,
                    c.file_format,
                    c.source_unit_type,
                    c.source_location,
                    c.section_title,
                    c.physical_page_number,
                    c.retrieval_profile
                FROM chunks c
                JOIN documents d
                  ON d.tenant_id = c.tenant_id
                 AND d.document_id = c.document_id
                 AND d.document_version = c.document_version
                JOIN unnest(%s::uuid[], %s::int[]) AS auth(doc_id, doc_ver)
                  ON c.document_id = auth.doc_id
                 AND c.document_version = auth.doc_ver
                WHERE c.tenant_id = %s
                  AND c.retrieval_profile = %s
                  AND d.extraction_status = 'complete'
                  AND c.truncated = FALSE
                ORDER BY c.chunk_id ASC;
                """,
                (doc_ids, doc_vers, ctx.tenant_id, retrieval_profile),
            )
            rows = cur.fetchall()

        records = [
            BM25ChunkRecord(
                chunk_id=r[0],
                document_id=r[1],
                document_name=r[2],
                document_version=int(r[3]),
                tenant_id=r[4],
                page_number=int(r[5]),
                text=r[6],
                file_format=r[7],
                source_unit_type=r[8],
                source_location=r[9],
                section_title=r[10],
                physical_page_number=int(r[11]) if r[11] is not None else None,
                retrieval_profile=r[12],
            )
            for r in rows
        ]
        idx = BM25Index(
            records,
            tenant_id=ctx.tenant_id,
            retrieval_profile=retrieval_profile,
            corpus_revision=rev,
            corpus_namespace=ns,
        )
        with self._lock:
            self._bm25_cache[key] = (rev, idx)
        return idx, False, rev

    def _dense_authorized_search(
        self,
        ctx: SecurityContext,
        query: str,
        authorized_versions: frozenset[AuthorizedResource],
        *,
        retrieval_profile: str,
        top_k: int,
    ) -> list[SearchResult]:
        q_vec = self.embedder.embed_query(query)
        literal = _format_vector_literal(q_vec)
        doc_ids = [d for d, _v in sorted(authorized_versions)]
        doc_vers = [v for _d, v in sorted(authorized_versions)]
        with rls_transaction(self.store._conn, ctx) as cur:
            cur.execute(
                """
                SELECT
                    c.chunk_id,
                    c.document_id::text,
                    c.document_name,
                    c.document_version,
                    c.tenant_id,
                    c.page_number,
                    c.text,
                    1 - (c.embedding <=> %s::vector) AS similarity,
                    c.file_format,
                    c.source_unit_type,
                    c.source_location,
                    c.section_title,
                    c.physical_page_number
                FROM chunks c
                JOIN documents d
                  ON d.tenant_id = c.tenant_id
                 AND d.document_id = c.document_id
                 AND d.document_version = c.document_version
                JOIN unnest(%s::uuid[], %s::int[]) AS auth(doc_id, doc_ver)
                  ON c.document_id = auth.doc_id
                 AND c.document_version = auth.doc_ver
                WHERE c.tenant_id = %s
                  AND c.model_name = %s
                  AND c.model_revision = %s
                  AND c.retrieval_profile = %s
                  AND d.extraction_status = 'complete'
                  AND c.truncated = FALSE
                ORDER BY c.embedding <=> %s::vector ASC, c.chunk_id ASC
                LIMIT %s;
                """,
                (
                    literal,
                    doc_ids,
                    doc_vers,
                    ctx.tenant_id,
                    self.embedder.model_name,
                    self.embedder.model_revision,
                    retrieval_profile,
                    literal,
                    top_k,
                ),
            )
            rows = cur.fetchall()
        return [
            SearchResult(
                rank=rank,
                score=float(row[7]),
                chunk_id=row[0],
                document_id=row[1],
                document_name=row[2],
                document_version=int(row[3]),
                tenant_id=row[4],
                page_number=int(row[5]),
                text=row[6],
                file_format=row[8],
                source_unit_type=row[9],
                source_location=row[10],
                section_title=row[11],
                physical_page_number=int(row[12]) if row[12] is not None else None,
                retrieval_method="dense",
                retrieval_profile=retrieval_profile,
                dense_score=float(row[7]),
                dense_rank=rank,
            )
            for rank, row in enumerate(rows, start=1)
        ]

    def retrieve(
        self,
        query: str,
        *,
        ctx: SecurityContext,
        config: HybridRetrievalConfig | None = None,
    ) -> HybridRetrievalOutput:
        """Execute permission-aware retrieval strictly bound to verified `ctx`."""
        fresh_ctx = self.security_repo.refresh_security_context(ctx)
        fresh_ctx.require_permission(Permission.QUERY_EXECUTE, action="query:execute")
        fresh_ctx.require_permission(Permission.DOCUMENT_READ, action="document:read")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        cfg = config or HybridRetrievalConfig()
        profile = cfg.retrieval_profile.strip() or "default"
        t_total = time.perf_counter()

        authorized_versions = self.security_repo.resolve_authorized_document_versions(fresh_ctx)
        if not authorized_versions:
            return HybridRetrievalOutput(
                results=(),
                diagnostics=RetrievalDiagnostics(
                    mode=cfg.mode,
                    retrieval_profile=profile,
                    returned_count=0,
                    total_ms=(time.perf_counter() - t_total) * 1000.0,
                ),
            )

        acl_fp = acl_cache_fingerprint(fresh_ctx, authorized_versions)
        bm25_results: list[SearchResult] = []
        dense_results: list[SearchResult] = []
        fused_results: list[SearchResult] = []
        cache_hit: bool | None = None
        corpus_rev: int | None = None
        bm25_ms = dense_ms = fusion_ms = rerank_ms = 0.0
        fallback_used = False
        fallback_reason: str | None = None

        if cfg.mode in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            idx, cache_hit, corpus_rev = self._load_authorized_bm25_index(
                fresh_ctx, authorized_versions, acl_fp, retrieval_profile=profile
            )
            bm25_results = idx.search(query, top_k=cfg.top_k if cfg.mode == "bm25" else cfg.bm25_k)
            bm25_ms = (time.perf_counter() - t0) * 1000.0

        if cfg.mode in ("dense", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            dense_results = self._dense_authorized_search(
                fresh_ctx,
                query,
                authorized_versions,
                retrieval_profile=profile,
                top_k=cfg.top_k if cfg.mode == "dense" else cfg.dense_k,
            )
            dense_ms = (time.perf_counter() - t0) * 1000.0

        if cfg.mode == "dense":
            final_results = tuple(dense_results[: cfg.top_k])
        elif cfg.mode == "bm25":
            final_results = tuple(bm25_results[: cfg.top_k])
        else:
            t0 = time.perf_counter()
            fused_results = reciprocal_rank_fusion(
                bm25_results,
                dense_results,
                k=cfg.rrf_k,
                top_k=cfg.top_k if cfg.mode == "hybrid" else cfg.fused_k,
            )
            fusion_ms = (time.perf_counter() - t0) * 1000.0
            if cfg.mode == "hybrid" or not fused_results:
                final_results = tuple(fused_results[: cfg.top_k])
            else:
                # Re-check exact `(doc_id, version)` ACLs immediately before reranking!
                still_allowed = self.security_repo.resolve_authorized_document_versions(fresh_ctx)
                safe_for_rerank = [
                    r for r in fused_results if (r.document_id, r.document_version) in still_allowed
                ]
                t0 = time.perf_counter()
                out = self._get_reranker().rerank(query, safe_for_rerank, top_k=cfg.top_k)
                rerank_ms = (time.perf_counter() - t0) * 1000.0
                final_results = out.results
                fallback_used = out.fallback_used
                fallback_reason = out.error

        return HybridRetrievalOutput(
            results=final_results,
            diagnostics=RetrievalDiagnostics(
                mode=cfg.mode,
                retrieval_profile=profile,
                bm25_candidates=tuple(bm25_results),
                dense_candidates=tuple(dense_results),
                fused_candidates=tuple(fused_results),
                reranked_candidates=final_results if cfg.mode == "hybrid_rerank" else (),
                bm25_ms=bm25_ms,
                dense_ms=dense_ms,
                fusion_ms=fusion_ms,
                rerank_ms=rerank_ms,
                total_ms=(time.perf_counter() - t_total) * 1000.0,
                bm25_count=len(bm25_results),
                dense_count=len(dense_results),
                fused_count=len(fused_results),
                returned_count=len(final_results),
                cache_hit=cache_hit,
                corpus_revision=corpus_rev,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
            ),
        )


class SecureDocumentService:
    """Authorized document ingestion, deletion, and metadata lookup with audit logging."""

    def __init__(
        self,
        store: PgVectorStore,
        embedder: LocalEmbedder,
        security_repo: SecurityRepository,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.security_repo = security_repo

    def ingest_file(
        self,
        ctx: SecurityContext,
        file_path: str | Path,
        *,
        retrieval_profile: str = "default",
        grant_owner_read: bool = False,
        **kwargs: Any,
    ):
        """Ingest a document under `ctx.tenant_id`. Default visibility is RESTRICTED."""
        ctx.require_permission(Permission.DOCUMENT_INGEST, action="document:ingest")
        res = self.store.ingest_file(
            file_path,
            self.embedder,
            tenant_id=ctx.tenant_id,
            retrieval_profile=retrieval_profile,
            **kwargs,
        )
        if grant_owner_read and ctx.has_permission(Permission.DOCUMENT_READ):
            self.security_repo.set_document_acl(
                tenant_id=ctx.tenant_id,
                document_id=res.document_id,
                document_version=res.document_version,
                principal_type="user",
                principal_id=ctx.user_id,
                effect="allow",
                permission="read",
            )
        self.security_repo.audit.record(
            event_type="document.ingested",
            outcome="success",
            reason_code=res.status,
            actor_user_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            target_resource_type="document",
            target_resource_id=f"{res.document_id}:v{res.document_version}",
            correlation_id=ctx.correlation_id,
        )
        return res

    def delete_document(self, ctx: SecurityContext, document_id: str) -> int:
        ctx.require_permission(Permission.DOCUMENT_DELETE, action="document:delete")
        with rls_transaction(self.store._conn, ctx) as cur:
            cur.execute(
                "DELETE FROM documents WHERE tenant_id = %s AND document_id = %s;",
                (ctx.tenant_id, document_id),
            )
            deleted = int(cur.rowcount or 0)
        self.security_repo.audit.record(
            event_type="document.deleted",
            outcome="success",
            reason_code="deleted" if deleted else "not_found",
            actor_user_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            target_resource_type="document",
            target_resource_id=document_id,
            correlation_id=ctx.correlation_id,
        )
        return deleted

    def get_document_metadata(
        self, ctx: SecurityContext, document_id: str, document_version: int | None = None
    ) -> dict[str, Any]:
        """Return metadata ONLY for the highest authorized version (never leaks restricted versions)."""
        fresh = self.security_repo.refresh_security_context(ctx)
        self.security_repo.require_document_read(fresh, document_id, document_version=document_version)
        authorized = self.security_repo.resolve_authorized_document_versions(fresh)
        allowed_vers = sorted(
            (v for d_id, v in authorized if d_id == document_id and (document_version is None or v == int(document_version))),
            reverse=True,
        )
        if not allowed_vers:
            raise ResourceAccessDeniedError("Access to requested document is denied.")
        target_ver = allowed_vers[0]
        with rls_transaction(self.store._conn, fresh) as cur:
            cur.execute(
                """
                SELECT document_id::text, document_name, document_version, file_format, total_pages
                FROM documents
                WHERE tenant_id = %s AND document_id = %s AND document_version = %s
                LIMIT 1;
                """,
                (fresh.tenant_id, document_id, target_ver),
            )
            row = cur.fetchone()
        if row is None:
            raise ResourceAccessDeniedError("Access to requested document is denied.")
        return {
            "document_id": row[0],
            "document_name": row[1],
            "document_version": int(row[2]),
            "file_format": row[3],
            "total_pages": int(row[4]),
        }


class SecureAgenticRetrieverAdapter:
    """Adapter exposing `SecureHybridRetriever` to the genuine LangGraph workflow.

    Reads the verified `SecurityContext` from a request-scoped `ContextVar` so no raw
    JWTs, signing secrets, or mutable authorization state are ever placed inside
    `AgenticRAGState` or LangGraph checkpoints.
    """

    def __init__(self, secure_retriever: SecureHybridRetriever) -> None:
        self._secure = secure_retriever
        self.store = secure_retriever.store
        self.embedder = secure_retriever.embedder
        self.security_repo = secure_retriever.security_repo
        self.reranker = secure_retriever._get_reranker()

    def get_reranker(self) -> CrossEncoderReranker:
        """Expose the lazy reusable cross-encoder reranker expected by LangGraph nodes."""
        return self._secure._get_reranker()

    def _require_ctx(self, tenant_id: str) -> SecurityContext:
        ctx = _ACTIVE_SECURITY_CONTEXT.get()
        if ctx is None:
            raise AuthorizationError(
                "No authenticated SecurityContext bound for secure LangGraph retrieval."
            )
        fresh = self.security_repo.refresh_security_context(ctx)
        fresh.require_tenant_match(tenant_id)
        return fresh

    def retrieve(
        self,
        query: str,
        *,
        tenant_id: str,
        config: HybridRetrievalConfig | None = None,
    ) -> HybridRetrievalOutput:
        ctx = self._require_ctx(tenant_id)
        return self._secure.retrieve(query, ctx=ctx, config=config)


class SecureAgenticRAGService:
    """Authenticated entry point wrapping the genuine Phase 4.1 LangGraph `StateGraph`.

    Security guarantees:
    - Refreshes active user/tenant/membership/roles/groups from PostgreSQL before execution.
    - Binds `SecurityContext` outside graph state via `ContextVar` (no JWTs in checkpoints).
    - Uses `SecureAgenticRetrieverAdapter` on ALL adaptive paths (dense, BM25, hybrid,
      rerank, query rewrites, subqueries, corrective retries).
    - Enforces `(tenant_id, user_id, retrieval_profile)` conversation thread ownership.
    - Tracks `(document_id, document_version)` provenance per thread; invalidates stale
      conversation history if any referenced document version is revoked between turns.
    - Revalidates every cited `(document_id, document_version)` before returning results.
    """

    def __init__(
        self,
        secure_retriever: SecureHybridRetriever,
        chat_model: LocalOllamaChatModel,
        security_repo: SecurityRepository,
        config: AgenticConfig | None = None,
        *,
        checkpointer: Any | None = None,
    ) -> None:
        self.secure_retriever = secure_retriever
        self.adapter = SecureAgenticRetrieverAdapter(secure_retriever)
        self.chat_model = chat_model
        self.security_repo = security_repo
        self.config = config or AgenticConfig()
        self.agentic_service = AgenticRAGService(
            self.adapter,  # type: ignore[arg-type]
            chat_model,
            self.config,
            checkpointer=checkpointer,
            candidate_authorizer=self._authorize_candidates_mid_graph,
        )
        self._lock = threading.Lock()
        self._thread_owners: dict[str, tuple[str, str, str]] = {}
        self._thread_resources: dict[str, set[AuthorizedResource]] = {}

    def _authorize_candidates_mid_graph(
        self, candidates: list[SearchResult], tenant_id: str, _stage: str
    ) -> list[SearchResult]:
        """Revalidate exact `(document_id, document_version)` ACLs at every critical graph node."""
        ctx = _ACTIVE_SECURITY_CONTEXT.get()
        if ctx is None:
            raise AuthorizationError("Missing SecurityContext during LangGraph authorization check.")
        fresh = self.security_repo.refresh_security_context(ctx)
        fresh.require_tenant_match(tenant_id)
        allowed = self.security_repo.resolve_authorized_document_versions(fresh)
        return [c for c in candidates if (c.document_id, int(c.document_version)) in allowed]

    def _verify_and_check_thread(
        self, ctx: SecurityContext, profile: str, thread_id: str
    ) -> None:
        with self._lock:
            owner = self._thread_owners.get(thread_id)
            expected = (ctx.tenant_id, ctx.user_id, profile)
            if owner is None:
                self._thread_owners[thread_id] = expected
                self._thread_resources.setdefault(thread_id, set())
                return
            if owner != expected:
                self.security_repo.audit.record(
                    event_type="authz.thread_denied",
                    outcome="denied",
                    reason_code="thread_owner_mismatch",
                    actor_user_id=ctx.user_id,
                    tenant_id=ctx.tenant_id,
                    target_resource_type="thread",
                    target_resource_id=thread_id,
                    correlation_id=ctx.correlation_id,
                )
                raise ResourceAccessDeniedError("Access to requested conversation thread is denied.")
            used_resources = set(self._thread_resources.get(thread_id, set()))

        if used_resources:
            allowed_now = self.security_repo.resolve_authorized_document_versions(ctx)
            if not used_resources.issubset(allowed_now):
                # Revoked evidence previously influenced this thread: sanitize stored history!
                ckpt_key = json.dumps(
                    [ctx.tenant_id, profile, thread_id], separators=(",", ":")
                )
                hashed = hashlib.sha256(ckpt_key.encode("utf-8")).hexdigest()
                with self.agentic_service._lock:
                    self.agentic_service._conversations.pop(hashed, None)
                with self._lock:
                    self._thread_resources[thread_id] = set()
                self.security_repo.audit.record(
                    event_type="authz.checkpoint_sanitized",
                    outcome="success",
                    reason_code="revoked_evidence_cleared",
                    actor_user_id=ctx.user_id,
                    tenant_id=ctx.tenant_id,
                    target_resource_type="thread",
                    target_resource_id=thread_id,
                    correlation_id=ctx.correlation_id,
                )

    def ask(
        self,
        query: str,
        *,
        ctx: SecurityContext,
        retrieval_profile: str | None = None,
        thread_id: str | None = None,
        history_override: list[dict[str, str]] | None = None,
    ) -> AgenticRAGResult:
        """Execute one authenticated LangGraph Agentic RAG turn."""
        fresh_ctx = self.security_repo.refresh_security_context(ctx)
        fresh_ctx.require_permission(Permission.QUERY_EXECUTE, action="query:execute")
        fresh_ctx.require_permission(Permission.DOCUMENT_READ, action="document:read")
        profile = (
            retrieval_profile.strip()
            if isinstance(retrieval_profile, str) and retrieval_profile.strip()
            else self.config.retrieval_profile
        )
        tid = (
            thread_id.strip()
            if thread_id and thread_id.strip()
            else f"thread-{uuid.uuid4().hex[:12]}"
        )
        self._verify_and_check_thread(fresh_ctx, profile, tid)

        # Ensure adapter reranker is refreshed safely via ContextVar-bound ACL check.
        token = _ACTIVE_SECURITY_CONTEXT.set(fresh_ctx)
        try:
            res = self.agentic_service.ask(
                query,
                tenant_id=fresh_ctx.tenant_id,
                retrieval_profile=profile,
                thread_id=tid,
                commit_history=False,
                history_override=history_override,  # type: ignore[arg-type]
            )
        finally:
            _ACTIVE_SECURITY_CONTEXT.reset(token)

        # Post-execution / pre-emission authorization check on ALL influencing evidence
        # (both generation context AND cited resources — not just citations!).
        influencing_resources: set[AuthorizedResource] = {
            (r.document_id, int(r.document_version)) for r in (res.generation_context_evidence or ())
        } | {(c.document_id, int(c.document_version)) for c in (res.citations or ())}

        if influencing_resources:
            allowed_after = self.security_repo.resolve_authorized_document_versions(fresh_ctx)
            if not influencing_resources.issubset(allowed_after):
                self.security_repo.audit.record(
                    event_type="authz.emission_suppressed",
                    outcome="denied",
                    reason_code="revoked_during_generation",
                    actor_user_id=fresh_ctx.user_id,
                    tenant_id=fresh_ctx.tenant_id,
                    target_resource_type="thread",
                    target_resource_id=tid,
                    correlation_id=fresh_ctx.correlation_id,
                )
                return AgenticRAGResult(
                    execution_id=res.execution_id,
                    thread_id=res.thread_id,
                    tenant_id=res.tenant_id,
                    retrieval_profile=res.retrieval_profile,
                    query=res.query,
                    answer=INSUFFICIENT_EVIDENCE_REPLY,
                    status=WorkflowStatus.INSUFFICIENT_EVIDENCE,
                    verification_status=VerificationStatus.UNVERIFIED,
                    abstained=True,
                    citations=(),
                    unknown_citations=(),
                    query_category=res.query_category,
                    subqueries=res.subqueries,
                    selected_mode=res.selected_mode,
                    sufficiency_status="insufficient",
                    subquery_coverage=res.subquery_coverage,
                    retrieval_attempts=res.retrieval_attempts,
                    rewrite_attempts=res.rewrite_attempts,
                    generation_attempts=res.generation_attempts,
                    validation_attempts=res.validation_attempts,
                    model_calls=res.model_calls,
                    reranker_invocations=res.reranker_invocations,
                    corpus_revision=res.corpus_revision,
                    total_ms=res.total_ms,
                    node_timings_ms=res.node_timings_ms,
                    trace=res.trace,
                    error="Protected evidence access was revoked before final emission.",
                )
            with self._lock:
                self._thread_resources.setdefault(tid, set()).update(influencing_resources)

        # Commit conversation history ONLY after final authorization succeeds!
        self.agentic_service.commit_conversation_turn(
            tenant_id=fresh_ctx.tenant_id,
            retrieval_profile=profile,
            thread_id=tid,
            query=query,
            answer=res.answer if not res.abstained else "",
        )

        self.security_repo.audit.record(
            event_type="agentic_query.completed",
            outcome="success",
            reason_code=res.status.value,
            actor_user_id=fresh_ctx.user_id,
            tenant_id=fresh_ctx.tenant_id,
            correlation_id=fresh_ctx.correlation_id,
            details={"mode": res.selected_mode, "citation_count": len(res.citations)},
        )
        return res


class SecureRAGService:
    """Authorized end-to-end RAG with thread ownership & pre-generation ACL revalidation."""

    def __init__(
        self,
        retriever: SecureHybridRetriever,
        llm_client: OllamaClient | Any,
        security_repo: SecurityRepository,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client
        self.security_repo = security_repo
        self._thread_owners: dict[str, tuple[str, str, str]] = {}
        self._lock = threading.Lock()

    def _verify_thread_owner(self, ctx: SecurityContext, profile: str, thread_id: str) -> None:
        with self._lock:
            owner = self._thread_owners.get(thread_id)
            expected = (ctx.tenant_id, ctx.user_id, profile)
            if owner is None:
                self._thread_owners[thread_id] = expected
            elif owner != expected:
                self.security_repo.audit.record(
                    event_type="authz.thread_denied",
                    outcome="denied",
                    reason_code="thread_owner_mismatch",
                    actor_user_id=ctx.user_id,
                    tenant_id=ctx.tenant_id,
                    target_resource_type="thread",
                    target_resource_id=thread_id,
                    correlation_id=ctx.correlation_id,
                )
                raise ResourceAccessDeniedError("Access to requested conversation thread is denied.")

    def ask(
        self,
        query: str,
        *,
        ctx: SecurityContext,
        retrieval_profile: str = "default",
        mode: str = "hybrid_rerank",
        top_k: int = 5,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        """Run authorized retrieval, re-check ACLs before generation, and return grounded output."""
        ctx.require_permission(Permission.QUERY_EXECUTE, action="query:execute")
        ctx.require_permission(Permission.DOCUMENT_READ, action="document:read")
        if thread_id:
            self._verify_thread_owner(ctx, retrieval_profile, thread_id)

        out = self.retriever.retrieve(
            query,
            ctx=ctx,
            config=HybridRetrievalConfig(
                mode=mode,  # type: ignore[arg-type]
                top_k=top_k,
                retrieval_profile=retrieval_profile,
            ),
        )
        # Pre-generation ACL revalidation: exclude any doc revoked mid-flight!
        still_allowed = self.security_repo.resolve_authorized_document_ids(ctx)
        safe_results = [r for r in out.results if r.document_id in still_allowed]

        context, available_citations = build_context_and_citations(safe_results)
        if not available_citations:
            self.security_repo.audit.record(
                event_type="query.completed",
                outcome="success",
                reason_code="insufficient_authorized_evidence",
                actor_user_id=ctx.user_id,
                tenant_id=ctx.tenant_id,
                correlation_id=ctx.correlation_id,
                details={"mode": mode, "authorized_results": 0},
            )
            return {
                "status": "insufficient_evidence",
                "answer": INSUFFICIENT_EVIDENCE_REPLY,
                "citations": [],
                "retrieved_doc_ids": [],
                "abstained": True,
            }

        messages = build_messages(query, context)
        try:
            resp = self.llm_client.chat(messages, temperature=0.0, num_predict=512)
        except OllamaError as err:
            return {"status": "llm_error", "answer": "", "citations": [], "error": str(err), "abstained": False}

        text = resp.text.strip()
        if classify_abstention(text) == "exact":
            return {
                "status": "insufficient_evidence",
                "answer": INSUFFICIENT_EVIDENCE_REPLY,
                "citations": [],
                "retrieved_doc_ids": [r.document_id for r in safe_results],
                "abstained": True,
            }
        used, unknown = extract_citations(text, available_citations)
        if unknown or not used:
            return {
                "status": "invalid_output",
                "answer": "",
                "citations": [],
                "retrieved_doc_ids": [r.document_id for r in safe_results],
                "abstained": False,
            }

        self.security_repo.audit.record(
            event_type="query.completed",
            outcome="success",
            reason_code="answered",
            actor_user_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            correlation_id=ctx.correlation_id,
            details={"mode": mode, "citation_count": len(used)},
        )
        return {
            "status": "answered",
            "answer": text,
            "citations": used,
            "retrieved_doc_ids": [r.document_id for r in safe_results],
            "abstained": False,
        }

