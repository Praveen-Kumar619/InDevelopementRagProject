"""Configuration and bounded execution budgets for Phase 4.1 Agentic RAG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RoutingPolicy = Literal["fixed", "heuristic", "llm_adaptive"]
RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]

VALID_ROUTING_POLICIES: tuple[str, ...] = ("fixed", "heuristic", "llm_adaptive")
VALID_RETRIEVAL_MODES: tuple[str, ...] = ("dense", "bm25", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class AgenticConfig:
    """Explicit, bounded configuration for stateful LangGraph RAG execution.

    Decouples retrieval routing, LLM evidence grading, sufficiency checking,
    and semantic answer grounding validation so each can be enabled independently.
    """

    routing_policy: RoutingPolicy = "heuristic"
    fixed_retrieval_mode: RetrievalMode = "hybrid_rerank"
    retrieval_profile: str = "default"
    top_k: int = 5
    bm25_k: int = 20
    dense_k: int = 20
    fused_k: int = 20
    rrf_k: int = 60
    max_candidates_retained: int = 12
    max_context_chars: int = 4000
    include_incomplete: bool = False
    strict_profile: bool = True

    # Execution & retry budgets
    max_retrieval_rounds: int = 3
    max_subqueries: int = 3
    max_query_rewrites: int = 2
    max_generation_attempts: int = 2
    max_validation_rounds: int = 2
    max_model_calls: int = 10
    max_graph_steps: int = 32
    max_wall_clock_seconds: float = 180.0
    max_corpus_revision_retries: int = 1

    # Independently configurable stage toggles
    enable_query_rewriting: bool = True
    enable_query_decomposition: bool = True
    enable_conditional_reranking: bool = True
    enable_evidence_grading: bool = True
    enable_llm_evidence_grading: bool = True
    enable_corrective_retrieval: bool = True
    enable_llm_grounding_check: bool = True
    enable_checkpointing: bool = True
    max_history_turns: int = 6
    max_query_chars: int = 1000
    temperature: float = 0.0
    num_predict: int = 512

    def __post_init__(self) -> None:
        if self.routing_policy not in VALID_ROUTING_POLICIES:
            raise ValueError(
                f"Invalid routing_policy '{self.routing_policy}'. "
                f"Choose from {VALID_ROUTING_POLICIES}."
            )
        if self.fixed_retrieval_mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"Invalid fixed_retrieval_mode '{self.fixed_retrieval_mode}'."
            )
        if self.top_k < 1 or self.max_candidates_retained < 1:
            raise ValueError("top_k and max_candidates_retained must be >= 1.")
        if self.max_retrieval_rounds < 1:
            raise ValueError("max_retrieval_rounds must be >= 1.")
        if self.max_subqueries < 1:
            raise ValueError("max_subqueries must be >= 1.")
        if self.max_query_rewrites < 0:
            raise ValueError("max_query_rewrites must be >= 0.")
        if self.max_corpus_revision_retries < 0:
            raise ValueError("max_corpus_revision_retries must be >= 0.")
        if self.max_generation_attempts < 1:
            raise ValueError("max_generation_attempts must be >= 1.")
        if self.max_validation_rounds < 1:
            raise ValueError("max_validation_rounds must be >= 1.")
        if self.max_model_calls < 1 or self.max_graph_steps < 5:
            raise ValueError("max_model_calls must be >= 1 and max_graph_steps >= 5.")
        if self.max_wall_clock_seconds <= 0:
            raise ValueError("max_wall_clock_seconds must be > 0.")
        if self.max_history_turns < 0:
            raise ValueError("max_history_turns must be >= 0.")
