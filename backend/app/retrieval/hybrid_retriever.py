"""Unified hybrid retrieval orchestrating dense, BM25, RRF, and cross-encoder reranking."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from app.embeddings.embedder import LocalEmbedder
from app.retrieval.bm25_search import BM25IndexManager
from app.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from app.retrieval.reranker import CrossEncoderReranker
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
    """Per-stage retrieval diagnostics without leaking unauthorized data."""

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
    total_ms: float = 0.0
    fallback_used: bool = False
    fallback_reason: str | None = None


@dataclass(frozen=True)
class HybridRetrievalOutput:
    """Final ranked chunks plus optional stage diagnostics."""

    results: tuple[SearchResult, ...]
    diagnostics: RetrievalDiagnostics


class HybridRetriever:
    """Tenant- and profile-scoped retriever supporting dense, BM25, hybrid, and reranking."""

    def __init__(
        self,
        store: PgVectorStore,
        embedder: LocalEmbedder,
        *,
        bm25_manager: BM25IndexManager | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25_manager = bm25_manager if bm25_manager is not None else BM25IndexManager()
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        *,
        tenant_id: str,
        config: HybridRetrievalConfig | None = None,
    ) -> HybridRetrievalOutput:
        """Execute the configured retrieval pipeline with tenant & profile isolation."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        tenant = require_tenant_id(tenant_id)
        cfg = config or HybridRetrievalConfig()
        profile = cfg.retrieval_profile.strip() or "default"

        t_total0 = time.perf_counter()
        bm25_results: list[SearchResult] = []
        dense_results: list[SearchResult] = []
        fused_results: list[SearchResult] = []
        bm25_ms = dense_ms = fusion_ms = rerank_ms = 0.0
        fallback_used = False
        fallback_reason: str | None = None

        if cfg.mode in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            bm25_index = self.bm25_manager.get_or_build(
                self.store,
                tenant_id=tenant,
                retrieval_profile=profile,
                include_incomplete=cfg.include_incomplete,
            )
            limit = cfg.top_k if cfg.mode == "bm25" else cfg.bm25_k
            bm25_results = bm25_index.search(query, top_k=limit)
            bm25_ms = (time.perf_counter() - t0) * 1000.0

        if cfg.mode in ("dense", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            q_vec = self.embedder.embed_query(query)
            limit = cfg.top_k if cfg.mode == "dense" else cfg.dense_k
            dense_results = self.store.search_similar(
                q_vec,
                tenant_id=tenant,
                model_name=self.embedder.model_name,
                model_revision=self.embedder.model_revision,
                top_k=limit,
                retrieval_profile=profile,
                include_incomplete=cfg.include_incomplete,
                strict_profile=cfg.strict_profile,
            )
            dense_ms = (time.perf_counter() - t0) * 1000.0

        if cfg.mode == "dense":
            final_results = tuple(dense_results[: cfg.top_k])
        elif cfg.mode == "bm25":
            final_results = tuple(bm25_results[: cfg.top_k])
        else:
            t0 = time.perf_counter()
            fused_limit = cfg.top_k if cfg.mode == "hybrid" else cfg.fused_k
            fused_results = reciprocal_rank_fusion(
                bm25_results,
                dense_results,
                k=cfg.rrf_k,
                top_k=fused_limit,
            )
            fusion_ms = (time.perf_counter() - t0) * 1000.0

            if cfg.mode == "hybrid" or not fused_results:
                final_results = tuple(fused_results[: cfg.top_k])
            else:
                t0 = time.perf_counter()
                active_reranker = (
                    self.reranker
                    if self.reranker is not None
                    else CrossEncoderReranker(offline_mode=self.embedder.offline_mode)
                )
                rerank_out = active_reranker.rerank(query, fused_results, top_k=cfg.top_k)
                rerank_ms = (time.perf_counter() - t0) * 1000.0
                final_results = rerank_out.results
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
            total_ms=total_ms,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )
        return HybridRetrievalOutput(results=final_results, diagnostics=diagnostics)


class LangChainRetrieverAdapter:
    """Thin adapter exposing `HybridRetriever` via LangChain-compatible `invoke()` / `get_relevant_documents()`."""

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
        """Return retrieved documents with metadata dicts compatible with LangChain Document fields."""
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
