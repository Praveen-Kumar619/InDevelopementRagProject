"""Local cross-encoder reranker with thread-safe lazy loading and strict output validation."""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from app.retrieval.vector_search import SearchResult

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_REVISION = "c5ee24cb16019beea0893ab7796b1df96625c6b8"
DEFAULT_RERANKER_MAX_LENGTH = 512


class RerankerError(Exception):
    """Raised when the cross-encoder reranker fails to load or score candidates."""


@dataclass(frozen=True)
class RerankOutput:
    """Reranked candidates plus explicit fallback, init, and truncation status."""

    results: tuple[SearchResult, ...]
    fallback_used: bool = False
    error: str | None = None
    init_ms: float = 0.0
    truncated_pairs: int = 0


def _normalize_scores(raw_scores: Any, expected_count: int) -> list[float]:
    """Validate prediction output shape, count, and finiteness."""
    if raw_scores is None:
        raise RerankerError("Reranker returned None instead of scores.")
    if isinstance(raw_scores, (str, bytes, dict)):
        raise RerankerError(
            f"Reranker returned invalid output type: {type(raw_scores).__name__}."
        )

    # Support NumPy arrays (checking shape explicitly) and Python sequences.
    shape = getattr(raw_scores, "shape", None)
    if shape is not None:
        if len(shape) == 1:
            if shape[0] != expected_count:
                raise RerankerError(
                    f"Reranker returned {shape[0]} scores for {expected_count} candidates."
                )
            items = list(raw_scores)
        elif len(shape) == 2 and shape[1] == 1:
            if shape[0] != expected_count:
                raise RerankerError(
                    f"Reranker returned {shape[0]} scores for {expected_count} candidates."
                )
            items = [row[0] for row in raw_scores]
        else:
            raise RerankerError(
                f"Reranker returned invalid score array shape {shape}; "
                f"expected ({expected_count},) or ({expected_count}, 1)."
            )
    else:
        try:
            items = list(raw_scores)
        except TypeError as error:
            raise RerankerError(
                f"Reranker returned non-iterable output: {type(raw_scores).__name__}."
            ) from error
        if len(items) != expected_count:
            raise RerankerError(
                f"Reranker returned {len(items)} scores for {expected_count} candidates."
            )

    scores: list[float] = []
    for idx, val in enumerate(items):
        if isinstance(val, bool):
            raise RerankerError(f"Reranker score at index {idx} is a boolean.")
        # Reject nested sequences/lists inside a flat list (ragged output).
        if isinstance(val, (list, tuple, dict, str, bytes)):
            raise RerankerError(
                f"Reranker score at index {idx} has invalid nested type {type(val).__name__}."
            )
        try:
            fval = float(val)
        except (TypeError, ValueError) as error:
            raise RerankerError(
                f"Reranker score at index {idx} is not convertible to float: {val!r}."
            ) from error
        if not math.isfinite(fval):
            raise RerankerError(
                f"Reranker returned non-finite score {fval!r} at index {idx}."
            )
        scores.append(fval)
    return scores


class CrossEncoderReranker:
    """Thread-safe lazy-loaded local CrossEncoder reranker (CPU default, zero external APIs).

    Input token budget policy:
    - Pairs are passed to CrossEncoder with `max_length=512` tokens (standard for
      `ms-marco-MiniLM-L-6-v2`).
    - When a tokenizer is exposed by the model, pairs exceeding `max_length` tokens
      are counted and reported via `RerankOutput.truncated_pairs` (and diagnostics)
      so callers know truncation occurred.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        model_revision: str | None = DEFAULT_RERANKER_REVISION,
        device: str = "cpu",
        batch_size: int = 16,
        max_length: int = DEFAULT_RERANKER_MAX_LENGTH,
        offline_mode: bool | None = None,
        fallback_on_error: bool = True,
        model: Any | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be non-empty.")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if max_length < 16:
            raise ValueError("max_length must be >= 16.")

        self.model_name = model_name.strip()
        self.model_revision = model_revision.strip() if model_revision else None
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.offline_mode = (
            os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"
            if offline_mode is None
            else offline_mode
        )
        self.fallback_on_error = fallback_on_error
        self._model = model
        self._load_lock = threading.Lock()
        self.load_count: int = 0
        self.last_init_ms: float = 0.0

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> Any:
        """Lazily load and cache the CrossEncoder model (thread-safe double-checked lock)."""
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            t0 = time.perf_counter()
            try:
                from sentence_transformers import CrossEncoder

                kwargs: dict[str, Any] = {
                    "device": self.device,
                    "max_length": self.max_length,
                }
                if self.offline_mode:
                    kwargs["local_files_only"] = True
                if self.model_revision:
                    kwargs["revision"] = self.model_revision
                self._model = CrossEncoder(self.model_name, **kwargs)
                self.load_count += 1
                self.last_init_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as error:
                raise RerankerError(
                    f"Failed to load local cross-encoder '{self.model_name}': {error}"
                ) from error
            return self._model

    def _count_truncated_pairs(self, model: Any, pairs: list[tuple[str, str]]) -> int:
        """Estimate how many (query, doc) pairs exceed `max_length` tokens."""
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            # Conservative fallback heuristic (~4 chars/token) when fake models lack tokenizers.
            char_budget = self.max_length * 4
            return sum(1 for q, d in pairs if (len(q) + len(d)) > char_budget)
        truncated = 0
        for q, d in pairs:
            try:
                enc = tokenizer(
                    q,
                    d,
                    truncation=False,
                    add_special_tokens=True,
                )
                input_ids = enc.get("input_ids", [])
                if len(input_ids) > self.max_length:
                    truncated += 1
            except Exception:
                # Never fail reranking solely because diagnostic token counting threw.
                continue
        return truncated

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        *,
        top_k: int = 5,
    ) -> RerankOutput:
        """Score (query, candidate.text) pairs and return top-k sorted results."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if not candidates:
            return RerankOutput(results=(), fallback_used=False)

        init_ms = 0.0
        try:
            was_loaded = self._model is not None
            model = self.load()
            if not was_loaded and self._model is not None:
                init_ms = self.last_init_ms
            clean_query = query.strip()
            pairs = [(clean_query, c.text) for c in candidates]
            truncated_pairs = self._count_truncated_pairs(model, pairs)
            raw_scores = model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
            scores = _normalize_scores(raw_scores, len(candidates))
        except Exception as error:
            if not self.fallback_on_error:
                if isinstance(error, RerankerError):
                    raise
                raise RerankerError(f"Cross-encoder scoring failed: {error}") from error
            return RerankOutput(
                results=tuple(candidates[:top_k]),
                fallback_used=True,
                error=str(error),
                init_ms=init_ms,
            )

        ranked = sorted(
            zip(candidates, scores),
            key=lambda pair: (-pair[1], pair[0].chunk_id),
        )
        reranked: list[SearchResult] = []
        for rank, (cand, r_score) in enumerate(ranked[:top_k], start=1):
            reranked.append(
                replace(
                    cand,
                    rank=rank,
                    score=r_score,
                    retrieval_method="hybrid_rerank",
                    rerank_score=r_score,
                )
            )
        return RerankOutput(
            results=tuple(reranked),
            fallback_used=False,
            init_ms=init_ms,
            truncated_pairs=truncated_pairs,
        )
