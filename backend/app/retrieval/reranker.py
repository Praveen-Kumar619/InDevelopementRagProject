"""Local cross-encoder reranker with lazy model loading and optional RRF fallback."""

from __future__ import annotations

import os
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
    """Reranked candidates plus explicit fallback status for diagnostics."""

    results: tuple[SearchResult, ...]
    fallback_used: bool = False
    error: str | None = None


class CrossEncoderReranker:
    """Lazy-loaded local CrossEncoder reranker (CPU by default, zero external APIs)."""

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

    def load(self) -> Any:
        """Lazily load and cache the CrossEncoder model."""
        if self._model is not None:
            return self._model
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
        except Exception as error:
            raise RerankerError(
                f"Failed to load local cross-encoder '{self.model_name}': {error}"
            ) from error
        return self._model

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

        try:
            model = self.load()
            pairs = [(query.strip(), c.text) for c in candidates]
            raw_scores = model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
            scores = [float(s) for s in raw_scores]
            if len(scores) != len(candidates):
                raise RerankerError(
                    f"Reranker returned {len(scores)} scores for {len(candidates)} candidates."
                )
        except Exception as error:
            if not self.fallback_on_error:
                if isinstance(error, RerankerError):
                    raise
                raise RerankerError(f"Cross-encoder scoring failed: {error}") from error
            return RerankOutput(
                results=tuple(candidates[:top_k]),
                fallback_used=True,
                error=str(error),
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
        return RerankOutput(results=tuple(reranked), fallback_used=False)
