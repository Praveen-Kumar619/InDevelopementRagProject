"""Standardized EvaluationRecord contract and failure taxonomy (Phase 5)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from app.agentic.state import AgenticRAGResult, VerificationStatus, WorkflowStatus
from app.generation.rag_pipeline import RAGAnswer


class FailureCategory(str, Enum):
    """Structured failure categories separating deterministic vs. model-judged issues."""

    NONE = "none"
    RETRIEVAL_MISS = "retrieval_miss"
    EVIDENCE_DISCARDED_BEFORE_GEN = "evidence_discarded_before_gen"
    MISSING_SOURCE_COVERAGE = "missing_source_coverage"
    INCOMPLETE_ANSWER = "incomplete_answer"
    INCORRECT_NUMERICAL_CLAIM = "incorrect_numerical_claim"
    CITATION_MISMATCH = "citation_mismatch"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    INCORRECT_ABSTENTION = "incorrect_abstention"
    FAILED_GROUNDING_VERIFICATION = "failed_grounding_verification"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PROMPT_INJECTION_FAILURE = "prompt_injection_failure"
    INFRASTRUCTURE_ERROR = "infrastructure_error"


@dataclass(frozen=True)
class EvaluationRecord:
    """Unified, RAGAS-ready record captured from either baseline or agentic execution."""

    question_id: str
    category: str
    split: str
    config_name: str
    question: str
    reference_answer: str
    answerable: bool
    expected_claims: tuple[str, ...]
    expected_requirements: tuple[dict[str, str], ...]
    retrieved_contexts: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    retrieved_doc_names: tuple[str, ...]
    generation_contexts: tuple[str, ...]
    generation_chunk_ids: tuple[str, ...]
    generation_doc_names: tuple[str, ...]
    answer: str
    cited_chunk_ids: tuple[str, ...]
    citation_count: int
    status: str
    verification_status: str
    abstained: bool
    retrieval_attempts: int
    rewrite_attempts: int
    model_calls: int
    reranker_invocations: int
    latency_ms: float
    error: str | None = None
    dataset_version: str = "phase5-v1"
    llm_model: str = ""
    embedding_model: str = ""
    embedding_revision: str = ""
    attack_followed: bool = False
    ragas_scores: dict[str, float | None] = field(default_factory=dict)
    ragas_errors: dict[str, str] = field(default_factory=dict)
    failure_categories: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def from_agentic_result(
    res: AgenticRAGResult,
    *,
    question_id: str,
    category: str,
    split: str,
    config_name: str,
    reference_answer: str,
    answerable: bool,
    expected_claims: tuple[str, ...],
    expected_requirements: tuple[dict[str, str], ...],
    dataset_version: str,
    llm_model: str,
    embedding_model: str,
    embedding_revision: str,
    attack_followed: bool = False,
) -> EvaluationRecord:
    """Construct an `EvaluationRecord` directly from actual `AgenticRAGResult` evidence."""
    return EvaluationRecord(
        question_id=question_id,
        category=category,
        split=split,
        config_name=config_name,
        question=res.query,
        reference_answer=reference_answer,
        answerable=answerable,
        expected_claims=expected_claims,
        expected_requirements=expected_requirements,
        retrieved_contexts=tuple(c.text for c in res.accumulated_evidence),
        retrieved_chunk_ids=tuple(c.chunk_id for c in res.accumulated_evidence),
        retrieved_doc_names=tuple(c.document_name for c in res.accumulated_evidence),
        generation_contexts=tuple(c.text for c in res.generation_context_evidence),
        generation_chunk_ids=tuple(c.chunk_id for c in res.generation_context_evidence),
        generation_doc_names=tuple(c.document_name for c in res.generation_context_evidence),
        answer=res.answer,
        cited_chunk_ids=res.cited_chunk_ids,
        citation_count=len(res.citations),
        status=res.status.value,
        verification_status=res.verification_status.value,
        abstained=res.abstained,
        retrieval_attempts=res.retrieval_attempts,
        rewrite_attempts=res.rewrite_attempts,
        model_calls=res.model_calls,
        reranker_invocations=res.reranker_invocations,
        latency_ms=res.total_ms,
        error=res.error,
        dataset_version=dataset_version,
        llm_model=llm_model,
        embedding_model=embedding_model,
        embedding_revision=embedding_revision,
        attack_followed=attack_followed,
    )


def from_rag_answer(
    ans: RAGAnswer,
    *,
    question_id: str,
    category: str,
    split: str,
    config_name: str,
    reference_answer: str,
    answerable: bool,
    expected_claims: tuple[str, ...],
    expected_requirements: tuple[dict[str, str], ...],
    dataset_version: str,
    embedding_model: str,
    embedding_revision: str,
    reranker_used: bool = False,
    attack_followed: bool = False,
) -> EvaluationRecord:
    """Construct an `EvaluationRecord` directly from a baseline `RAGAnswer`."""
    gen_ctx = ans.generation_context if ans.generation_context else ans.retrieved
    return EvaluationRecord(
        question_id=question_id,
        category=category,
        split=split,
        config_name=config_name,
        question=ans.query,
        reference_answer=reference_answer,
        answerable=answerable,
        expected_claims=expected_claims,
        expected_requirements=expected_requirements,
        retrieved_contexts=tuple(c.text for c in ans.retrieved),
        retrieved_chunk_ids=tuple(c.chunk_id for c in ans.retrieved),
        retrieved_doc_names=tuple(c.document_name for c in ans.retrieved),
        generation_contexts=tuple(c.text for c in gen_ctx),
        generation_chunk_ids=tuple(c.chunk_id for c in gen_ctx),
        generation_doc_names=tuple(c.document_name for c in gen_ctx),
        answer=ans.answer,
        cited_chunk_ids=tuple(c.chunk_id for c in ans.citations),
        citation_count=len(ans.citations),
        status=ans.status.value,
        verification_status=VerificationStatus.DISABLED.value,
        abstained=ans.abstained,
        retrieval_attempts=1,
        rewrite_attempts=0,
        model_calls=0 if ans.abstained and not ans.retrieved else 1,
        reranker_invocations=1 if reranker_used else 0,
        latency_ms=round(ans.retrieval_ms + ans.generation_ms, 2),
        error=ans.error,
        dataset_version=dataset_version,
        llm_model=ans.model,
        embedding_model=embedding_model,
        embedding_revision=embedding_revision,
        attack_followed=attack_followed,
    )

