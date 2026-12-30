"""Typed LangGraph state, verification enums, and RAGAS-ready result types (Phase 4.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, TypedDict

from app.generation.prompts import Citation
from app.retrieval.vector_search import SearchResult

QueryCategory = Literal[
    "exact_identifier",
    "semantic_factual",
    "ambiguous",
    "comparison",
    "multi_part",
    "multi_document",
    "follow_up",
    "unsupported",
]

RelevanceLabel = Literal[
    "directly_relevant",
    "partially_relevant",
    "irrelevant",
    "contradictory",
]

SufficiencyStatus = Literal[
    "sufficient",
    "partially_sufficient",
    "insufficient",
    "conflicting",
    "unknown",
]


class VerificationStatus(str, Enum):
    """Explicit semantic grounding verification state (distinct from citation syntax)."""

    VERIFIED = "verified"
    CONTRADICTED = "contradicted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNVERIFIED = "unverified"
    VERIFICATION_ERROR = "verification_error"
    DISABLED = "disabled"


class WorkflowStatus(str, Enum):
    """Explicit final status distinguishing grounded, partial, abstained, and error outcomes."""

    ANSWERED = "answered"
    PARTIAL_ANSWER = "partial_answer"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNVERIFIED = "unverified"
    INVALID_OUTPUT = "invalid_output"
    LLM_ERROR = "llm_error"
    BUDGET_EXHAUSTED = "budget_exhausted"


class TraceEvent(TypedDict):
    """Concise, content-safe structured trace entry recorded per graph node."""

    node: str
    duration_ms: float
    decision: str
    details: dict[str, Any]


class ConversationTurn(TypedDict):
    """Bounded prior conversation turn (never treated as authoritative document evidence)."""

    role: Literal["user", "assistant"]
    content: str


class QueryRequirement(TypedDict):
    """Stable identifier for one factual requirement derived from the original question."""

    req_id: str
    text: str
    is_original: bool


class RetrievalRoundRecord(TypedDict):
    """Metadata for a single retrieval attempt (no raw confidential text)."""

    attempt: int
    req_id: str
    query: str
    mode: str
    corpus_revision: int | None
    chunk_ids: list[str]
    document_names: list[str]
    depth: int


class GradedChunk(TypedDict):
    """Structured relevance decision bound to a real retrieved chunk_id."""

    chunk_id: str
    label: RelevanceLabel
    reason: str
    supports_subqueries: list[str]


class ClaimVerificationRecord(TypedDict):
    """Structured claim-level grounding decision validated against actual sources."""

    claim: str
    citations: list[str]
    supported: bool
    evidence_ref: str
    contradiction: bool


class AnswerValidationRecord(TypedDict):
    """Separated citation-syntax vs. semantic-grounding validation record."""

    passed: bool
    citation_syntax_ok: bool
    grounding_ok: bool
    verification_status: str  # VerificationStatus value
    addresses_question: bool
    subquestions_covered: bool
    unsupported_claims_detected: bool
    recovery_action: str  # "none" | "regenerate" | "retrieve_more" | "abstain" | "error"
    claim_checks: list[ClaimVerificationRecord]
    reason: str
    verdict_source: str  # "deterministic_syntax_only" | "deterministic+llm" | "llm_error" | "disabled"


class AgenticRAGState(TypedDict, total=False):
    """Typed state flowing through the LangGraph StateGraph.

    Authorization note: `tenant_id` and `retrieval_profile` are populated from
    trusted invocation context and MUST NEVER be modified by model outputs or
    query rewrites.
    """

    # Execution & trusted scope identity
    execution_id: str
    thread_id: str
    tenant_id: str
    retrieval_profile: str
    start_time_monotonic: float

    # Query & conversation context
    original_query: str
    current_query: str
    conversation_history: list[ConversationTurn]
    query_category: QueryCategory
    query_complexity: Literal["simple", "moderate", "complex"]
    query_plan: str
    requirements: list[QueryRequirement]
    subqueries: list[str]
    needs_rewrite_flag: bool
    rewrite_applied: bool
    attempted_queries: list[str]
    attempted_combinations: list[str]
    attempted_modes: list[str]

    # Retrieval & multi-stage evidence tracking (Phase 4.1)
    selected_mode: str
    should_rerank: bool
    routing_reason: str
    retrieval_depth_multiplier: int
    retrieval_rounds: list[RetrievalRoundRecord]
    current_candidates: list[SearchResult]
    accumulated_evidence: list[SearchResult]
    reranked_evidence: list[SearchResult]
    generation_context_evidence: list[SearchResult]
    evidence_sources_by_chunk: dict[str, list[str]]
    corpus_revision: int | None
    corpus_revision_retries: int
    corpus_revision_conflict: bool
    cache_hits: list[bool]
    reranker_invocations: int
    reranker_fallback_used: bool

    # Grading & sufficiency
    graded_chunks: list[GradedChunk]
    relevant_evidence: list[SearchResult]
    sufficiency_status: SufficiencyStatus
    subquery_coverage: dict[str, bool]
    missing_subqueries: list[str]
    grading_notes: str

    # Attempts & budgets
    retrieval_attempts: int
    rewrite_attempts: int
    generation_attempts: int
    validation_attempts: int
    model_calls: int
    corrective_action: str
    needs_corrective_retrieval: bool
    needs_regeneration: bool
    recovery_route: str  # "finalize" | "generate_answer" | "plan_corrective_retrieval"

    # Generation & validation outputs
    draft_answer: str
    final_answer: str
    citations: list[Citation]
    cited_chunk_ids: list[str]
    unknown_citations: list[str]
    answer_validation: AnswerValidationRecord
    error: str | None
    workflow_status: str

    # Observability
    trace: list[TraceEvent]
    node_timings_ms: dict[str, float]


@dataclass(frozen=True)
class AgenticRAGResult:
    """Typed, RAGAS-ready output exposing actual execution evidence stages."""

    execution_id: str
    thread_id: str
    tenant_id: str
    retrieval_profile: str
    query: str
    answer: str
    status: WorkflowStatus
    verification_status: VerificationStatus
    abstained: bool
    citations: tuple[Citation, ...]
    unknown_citations: tuple[str, ...]
    query_category: str
    subqueries: tuple[str, ...]
    selected_mode: str
    sufficiency_status: str
    subquery_coverage: dict[str, bool]
    retrieval_attempts: int
    rewrite_attempts: int
    generation_attempts: int
    validation_attempts: int
    model_calls: int
    reranker_invocations: int
    corpus_revision: int | None
    total_ms: float
    node_timings_ms: dict[str, float] = field(default_factory=dict)
    trace: tuple[TraceEvent, ...] = ()
    error: str | None = None
    validation_reason: str | None = None
    # Explicit evidence stage contracts (for benchmarking & Phase 5 RAGAS)
    retrieval_rounds: tuple[RetrievalRoundRecord, ...] = ()
    accumulated_evidence: tuple[SearchResult, ...] = ()
    reranked_evidence: tuple[SearchResult, ...] = ()
    relevant_evidence: tuple[SearchResult, ...] = ()
    generation_context_evidence: tuple[SearchResult, ...] = ()
    cited_chunk_ids: tuple[str, ...] = ()
    claim_checks: tuple[ClaimVerificationRecord, ...] = ()
