"""Reciprocal Rank Fusion (RRF) for combining sparse and dense retrieval rankings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from app.retrieval.vector_search import SearchResult

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    bm25_results: Sequence[SearchResult],
    dense_results: Sequence[SearchResult],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int = 20,
) -> list[SearchResult]:
    """Combine sparse (BM25) and dense ranked lists using RRF(d) = sum(1 / (k + rank_i)).

    Deduplicates by `chunk_id`, preserves original per-method ranks and scores,
    and breaks ties deterministically by `(-rrf_score, chunk_id)`.
    """
    if k < 1:
        raise ValueError("RRF constant k must be >= 1.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    if not bm25_results and not dense_results:
        return []

    fused_scores: dict[str, float] = {}
    base_records: dict[str, SearchResult] = {}
    bm25_meta: dict[str, tuple[float, int]] = {}
    dense_meta: dict[str, tuple[float, int]] = {}

    for rank, item in enumerate(bm25_results, start=1):
        cid = item.chunk_id
        effective_rank = item.bm25_rank if item.bm25_rank is not None else rank
        effective_score = item.bm25_score if item.bm25_score is not None else item.score
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (k + effective_rank))
        bm25_meta.setdefault(cid, (effective_score, effective_rank))
        base_records.setdefault(cid, item)

    for rank, item in enumerate(dense_results, start=1):
        cid = item.chunk_id
        effective_rank = item.dense_rank if item.dense_rank is not None else rank
        effective_score = item.dense_score if item.dense_score is not None else item.score
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (k + effective_rank))
        dense_meta.setdefault(cid, (effective_score, effective_rank))
        base_records.setdefault(cid, item)

    ordered = sorted(
        fused_scores.items(),
        key=lambda pair: (-pair[1], pair[0]),
    )

    fused: list[SearchResult] = []
    for final_rank, (cid, rrf_score) in enumerate(ordered[:top_k], start=1):
        base = base_records[cid]
        b_score, b_rank = bm25_meta.get(cid, (None, None))
        d_score, d_rank = dense_meta.get(cid, (None, None))
        fused.append(
            replace(
                base,
                rank=final_rank,
                score=float(rrf_score),
                retrieval_method="hybrid_rrf",
                bm25_score=b_score,
                bm25_rank=b_rank,
                dense_score=d_score,
                dense_rank=d_rank,
                rrf_score=float(rrf_score),
            )
        )
    return fused
