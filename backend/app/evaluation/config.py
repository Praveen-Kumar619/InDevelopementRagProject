"""Configuration for Phase 5 RAGAS evaluation and regression gating."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalConfig:
    """Configuration controlling evaluation execution, RAGAS metrics, and resumability."""

    dataset_version: str = "phase5-v1"
    split: str = "eval"
    retrieval_profile: str = "p5-token"
    top_k: int = 5
    max_context_chars: int = 4000
    metrics: tuple[str, ...] = (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    )
    run_ragas: bool = True
    seed: int = 42
    ollama_model: str = "llama3:latest"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class RegressionThresholds:
    """Configurable, conservative maximum allowed degradations against an approved baseline.

    Note: these are starting project thresholds for the synthetic Phase 5 dataset,
    NOT universal production SLAs.
    """

    max_evidence_recall_drop: float = 0.05
    max_multi_evidence_coverage_drop: float = 0.05
    max_faithfulness_drop: float = 0.08
    max_context_precision_drop: float = 0.08
    max_context_recall_drop: float = 0.08
    max_incorrect_abstention_increase: float = 0.10
    max_citation_failure_increase: float = 0.05
    max_budget_exhaustion_increase: float = 0.05
    max_latency_ratio: float = 2.0  # Warn/fail if mean latency > 2x baseline under same hardware

