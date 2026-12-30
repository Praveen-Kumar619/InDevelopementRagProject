"""Unified hybrid retrieval orchestrating dense, BM25, RRF, and cross-encoder reranking."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from app.embeddings.embedder import LocalEmbedder
from app.retrieval.bm25_search import BM25IndexManager
from app.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.scope import validate_candidate_scope
from app.retrieval.vector_search import SearchResult
from app.storage.pgvector_store import PgVectorStore, require_tenant_id

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
VALID_RETRIEVAL_MODES: tuple[str, ...] = ("dense", "bm25", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class HybridRetrievalConfig:
    """Configuration for dense, BM25, RRF, and reranking stages."""

    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = 5
    bm25_k: int = 20
    dense_k: int = 20
    fused_k: int = 20
    rrf_k: int = DEFAULT_RRF_K
    retrieval_profile: str = "default"
    include_incomplete: bool = False
    strict_profile: bool = True

    def __post_init__(self) -> None:
        if self.mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"Invalid retrieval mode '{self.mode}'. Choose from {VALID_RETRIEVAL_MODES}."
            )
        if self.top_k < 1 or self.bm25_k < 1 or self.dense_k < 1 or self.fused_k < 1:
            raise ValueError("top_k, bm25_k, dense_k, and fused_k must be >= 1.")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1.")


@dataclass(frozen=True)
class RetrievalDiagnostics:
    """Per-stage retrieval diagnostics without leaking unauthorized data or credentials."""

    mode: str
    retrieval_profile: str
    bm25_candidates: tuple[SearchResult, ...] = ()
    dense_candidates: tuple[SearchResult, ...] = ()
    fused_candidates: tuple[SearchResult, ...] = ()
    reranked_candidates: tuple[SearchResult, ...] = ()
    bm25_ms: float = 0.0
    dense_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    reranker_init_ms: float = 0.0
    total_ms: float = 0.0
    bm25_count: int = 0
    dense_count: int = 0
    fused_count: int = 0
    returned_count: int = 0
    cache_hit: bool | None = None
    corpus_revision: int | None = None
    reranker_truncated_pairs: int = 0
    fallback_used: bool = False
    fallback_reason: str | None = None


@dataclass(frozen=True)
class HybridRetrievalOutput:
    """Final ranked chunks plus stage diagnostics."""

    results: tuple[SearchResult, ...]
    diagnostics: RetrievalDiagnostics


class HybridRetriever:
    """Tenant- and profile-scoped retriever supporting dense, BM25, hybrid, and reranking.

    Lifecycle & reuse:
    - Owns or receives a reusable `BM25IndexManager` and lazily constructed
      `CrossEncoderReranker` shared across multiple queries.
    - Dense-only, BM25-only, and non-reranked hybrid queries never instantiate
      or load the cross-encoder model.
    - Model initialization is protected by a lock so concurrent first-use
      requests do not construct multiple reranker instances.
    - Use `with_store(new_store)` when replacing a database connection so cached
      models and revision-validated BM25 indexes remain reusable without holding
      a stale/closed connection.
    """

    def __init__(
        self,
        store: PgVectorStore,
        embedder: LocalEmbedder,
        *,
        bm25_manager: BM25IndexManager | None = None,
        reranker: CrossEncoderReranker | None = None,
        reranker_factory: Callable[[], CrossEncoderReranker] | None = None,
        reranker_fallback_on_error: bool = True,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25_manager = bm25_manager if bm25_manager is not None else BM25IndexManager()
        self._reranker: CrossEncoderReranker | None = reranker
        self._reranker_factory = reranker_factory
        self._reranker_fallback_on_error = reranker_fallback_on_error
        self._reranker_lock = threading.Lock()

    @property
    def reranker(self) -> CrossEncoderReranker | None:
        return self._reranker

    def get_reranker(self) -> CrossEncoderReranker:
        """Return the shared reranker instance, constructing it lazily at most once."""
        if self._reranker is not None:
            return self._reranker
        with self._reranker_lock:
            if self._reranker is None:
                if self._reranker_factory is not None:
                    self._reranker = self._reranker_factory()
                else:
                    self._reranker = CrossEncoderReranker(
                        offline_mode=self.embedder.offline_mode,
                        fallback_on_error=self._reranker_fallback_on_error,
                    )
            return self._reranker

    def with_store(self, store: PgVectorStore) -> HybridRetriever:
        """Return a retriever sharing the same embedder, BM25 manager, and reranker with a new store."""
        clone = HybridRetriever(
            store,
            self.embedder,
            bm25_manager=self.bm25_manager,
            reranker=self._reranker,
            reranker_factory=self._reranker_factory,
            reranker_fallback_on_error=self._reranker_fallback_on_error,
        )
        return clone

    def retrieve(
        self,
        query: str,
        *,
        tenant_id: str,
        config: HybridRetrievalConfig | None = None,
    ) -> HybridRetrievalOutput:
        """Execute the configured retrieval pipeline with aligned tenant & profile scope."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        tenant = require_tenant_id(tenant_id)
        cfg = config or HybridRetrievalConfig()
        profile = cfg.retrieval_profile.strip() or "default"

        t_total0 = time.perf_counter()
        bm25_results: list[SearchResult] = []
        dense_results: list[SearchResult] = []
        fused_results: list[SearchResult] = []
        bm25_ms = dense_ms = fusion_ms = rerank_ms = reranker_init_ms = 0.0
        cache_hit: bool | None = None
        corpus_revision: int | None = None
        reranker_truncated_pairs = 0
        fallback_used = False
        fallback_reason: str | None = None

        if cfg.mode in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            bm25_index, cache_hit = self.bm25_manager.get_or_build_with_status(
                self.store,
                tenant_id=tenant,
                retrieval_profile=profile,
                include_incomplete=cfg.include_incomplete,
                model_name=self.embedder.model_name,
                model_revision=self.embedder.model_revision,
                strict_profile=cfg.strict_profile,
            )
            corpus_revision = bm25_index.corpus_revision
            limit = cfg.top_k if cfg.mode == "bm25" else cfg.bm25_k
            bm25_results = validate_candidate_scope(
                bm25_index.search(query, top_k=limit),
                tenant_id=tenant,
                retrieval_profile=profile,
                stage="bm25",
            )
            bm25_ms = (time.perf_counter() - t0) * 1000.0

        if cfg.mode in ("dense", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            if corpus_revision is None and hasattr(self.store, "get_corpus_revision"):
                corpus_revision = int(
                    self.store.get_corpus_revision(
                        tenant_id=tenant, retrieval_profile=profile
                    )
                )
            q_vec = self.embedder.embed_query(query)
            limit = cfg.top_k if cfg.mode == "dense" else cfg.dense_k
            dense_results = validate_candidate_scope(
                self.store.search_similar(
                    q_vec,
                    tenant_id=tenant,
                    model_name=self.embedder.model_name,
                    model_revision=self.embedder.model_revision,
                    top_k=limit,
                    retrieval_profile=profile,
                    include_incomplete=cfg.include_incomplete,
                    strict_profile=cfg.strict_profile,
                ),
                tenant_id=tenant,
                retrieval_profile=profile,
                stage="dense",
            )
            dense_ms = (time.perf_counter() - t0) * 1000.0

        if cfg.mode == "dense":
            final_results = tuple(dense_results[: cfg.top_k])
        elif cfg.mode == "bm25":
            final_results = tuple(bm25_results[: cfg.top_k])
        else:
            t0 = time.perf_counter()
            fused_limit = cfg.top_k if cfg.mode == "hybrid" else cfg.fused_k
            fused_results = validate_candidate_scope(
                reciprocal_rank_fusion(
                    bm25_results,
                    dense_results,
                    k=cfg.rrf_k,
                    top_k=fused_limit,
                ),
                tenant_id=tenant,
                retrieval_profile=profile,
                stage="fusion",
            )
            fusion_ms = (time.perf_counter() - t0) * 1000.0

            if cfg.mode == "hybrid" or not fused_results:
                final_results = tuple(fused_results[: cfg.top_k])
            else:
                t0 = time.perf_counter()
                active_reranker = self.get_reranker()
                rerank_out = active_reranker.rerank(query, fused_results, top_k=cfg.top_k)
                rerank_ms = (time.perf_counter() - t0) * 1000.0
                reranker_init_ms = rerank_out.init_ms
                reranker_truncated_pairs = rerank_out.truncated_pairs
                final_results = tuple(
                    validate_candidate_scope(
                        rerank_out.results,
                        tenant_id=tenant,
                        retrieval_profile=profile,
                        stage="rerank",
                    )
                )
                fallback_used = rerank_out.fallback_used
                fallback_reason = rerank_out.error

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        diagnostics = RetrievalDiagnostics(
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
            reranker_init_ms=reranker_init_ms,
            total_ms=total_ms,
            bm25_count=len(bm25_results),
            dense_count=len(dense_results),
            fused_count=len(fused_results),
            returned_count=len(final_results),
            cache_hit=cache_hit,
            corpus_revision=corpus_revision,
            reranker_truncated_pairs=reranker_truncated_pairs,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )
        return HybridRetrievalOutput(results=final_results, diagnostics=diagnostics)


class LangChainRetrieverAdapter:
    """Lightweight dict-returning compatibility wrapper around `HybridRetriever`.

    Note: this adapter returns plain `{page_content, metadata}` dictionaries, not
    actual `langchain_core.documents.Document` objects. Genuine LangChain/LangGraph
    integration is planned for Phase 4.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        tenant_id: str,
        config: HybridRetrievalConfig | None = None,
    ) -> None:
        self.retriever = retriever
        self.tenant_id = require_tenant_id(tenant_id)
        self.config = config or HybridRetrievalConfig()

    def get_relevant_documents(self, query: str) -> list[dict[str, Any]]:
        """Return retrieved documents as dicts shaped like LangChain Document fields."""
        out = self.retriever.retrieve(query, tenant_id=self.tenant_id, config=self.config)
        return [
            {
                "page_content": r.text,
                "metadata": {
                    "chunk_id": r.chunk_id,
                    "document_id": r.document_id,
                    "document_name": r.document_name,
                    "document_version": r.document_version,
                    "tenant_id": r.tenant_id,
                    "physical_page_number": r.physical_page_number,
                    "source_location": r.source_location,
                    "retrieval_method": r.retrieval_method,
                    "retrieval_profile": r.retrieval_profile,
                    "score": r.score,
                },
            }
            for r in out.results
        ]

    def invoke(self, query: str) -> list[dict[str, Any]]:
        return self.get_relevant_documents(query)
