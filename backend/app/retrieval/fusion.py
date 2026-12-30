"""Reciprocal Rank Fusion (RRF) for combining sparse and dense retrieval rankings."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

from app.retrieval.vector_search import SearchResult
from app.storage.pgvector_store import TenantIsolationError

DEFAULT_RRF_K = 60


def _validate_rank(rank: object, *, label: str) -> int:
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"Invalid {label} rank {rank!r}; expected an integer >= 1.")
    return rank


def _validate_score(score: object, *, label: str) -> float:
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"Invalid {label} score {score!r}; expected a finite number.")
    value = float(score)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {label} score {score!r} is not allowed in RRF.")
    return value


def _assert_same_chunk_identity(existing: SearchResult, incoming: SearchResult) -> None:
    """Reject conflicting tenant, document, version, or profile metadata for one chunk_id."""
    if existing.tenant_id != incoming.tenant_id:
        raise TenantIsolationError(
            f"Conflicting tenant_id for chunk_id '{existing.chunk_id}': "
            f"'{existing.tenant_id}' vs '{incoming.tenant_id}'."
        )
    if existing.document_id != incoming.document_id:
        raise ValueError(
            f"Conflicting document_id for chunk_id '{existing.chunk_id}': "
            f"'{existing.document_id}' vs '{incoming.document_id}'."
        )
    if existing.document_version != incoming.document_version:
        raise ValueError(
            f"Conflicting document_version for chunk_id '{existing.chunk_id}': "
            f"{existing.document_version} vs {incoming.document_version}."
        )
    if existing.retrieval_profile != incoming.retrieval_profile:
        raise ValueError(
            f"Conflicting retrieval_profile for chunk_id '{existing.chunk_id}': "
            f"'{existing.retrieval_profile}' vs '{incoming.retrieval_profile}'."
        )


def _deduplicate_method_list(
    results: Sequence[SearchResult],
    *,
    method: str,
    base_records: dict[str, SearchResult],
) -> dict[str, tuple[float, int]]:
    """Collapse duplicates within a single method's ranked list, keeping the best valid rank.

    Policy: for repeated `chunk_id` entries inside the same retrieval method list,
    each chunk contributes at most once using its lowest (best) valid 1-based rank.
    If two entries share the exact same rank, the higher score is kept.
    """
    best_by_id: dict[str, tuple[float, int]] = {}
    for pos, item in enumerate(results, start=1):
        cid = item.chunk_id
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"Empty chunk_id encountered in {method} results.")

        raw_rank = item.bm25_rank if method == "bm25" else item.dense_rank
        effective_rank = _validate_rank(
            raw_rank if raw_rank is not None else pos,
            label=f"{method} chunk '{cid}'",
        )
        raw_score = item.bm25_score if method == "bm25" else item.dense_score
        effective_score = _validate_score(
            raw_score if raw_score is not None else item.score,
            label=f"{method} chunk '{cid}'",
        )

        if cid in base_records:
            _assert_same_chunk_identity(base_records[cid], item)
        else:
            base_records[cid] = item

        prev = best_by_id.get(cid)
        if prev is None:
            best_by_id[cid] = (effective_score, effective_rank)
        else:
            prev_score, prev_rank = prev
            if effective_rank < prev_rank or (
                effective_rank == prev_rank and effective_score > prev_score
            ):
                best_by_id[cid] = (effective_score, effective_rank)
    return best_by_id


def reciprocal_rank_fusion(
    bm25_results: Sequence[SearchResult],
    dense_results: Sequence[SearchResult],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int = 20,
) -> list[SearchResult]:
    """Combine sparse (BM25) and dense ranked lists using RRF(d) = sum(1 / (k + rank_i)).

    Guarantees:
    - Each unique `chunk_id` contributes at most once per retrieval method (keeping
      the best valid rank when duplicated within a single list).
    - Conflicting tenant/document/version/profile metadata for a `chunk_id` is rejected.
    - Invalid ranks (<1, bool, non-int) and non-finite scores raise `ValueError`.
    - Deterministic tie-breaking by `(-rrf_score, chunk_id)`.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("RRF constant k must be an integer >= 1.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be an integer >= 1.")

    if not bm25_results and not dense_results:
        return []

    base_records: dict[str, SearchResult] = {}
    bm25_meta = _deduplicate_method_list(
        bm25_results, method="bm25", base_records=base_records
    )
    dense_meta = _deduplicate_method_list(
        dense_results, method="dense", base_records=base_records
    )

    fused_scores: dict[str, float] = {}
    for cid, (_, effective_rank) in bm25_meta.items():
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (k + effective_rank))
    for cid, (_, effective_rank) in dense_meta.items():
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (k + effective_rank))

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
