"""Standardized EvaluationRecord contract with explicit generation-context tracking (Phase 5.1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from app.agentic.state import AgenticRAGResult, VerificationStatus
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
    """Unified, RAGAS-ready record captured from either baseline or agentic execution.

    Distinguishes:
    - `generation_context_provided=True` with `generation_contexts=()` -> LLM genuinely got NO context.
    - `generation_context_provided=False` -> legacy caller did not record generation context metadata.
    """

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
    generation_context_provided: bool = True
    ragas_scores: dict[str, float | None] = field(default_factory=dict)
    ragas_status: dict[str, str] = field(default_factory=dict)  # "evaluated"|"inapplicable"|"error"
    ragas_errors: dict[str, str] = field(default_factory=dict)
    failure_categories: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationRecord:
        """Deserialize a checkpointed record preserving tuples and explicit metadata."""
        return cls(
            question_id=str(data["question_id"]),
            category=str(data["category"]),
            split=str(data["split"]),
            config_name=str(data["config_name"]),
            question=str(data["question"]),
            reference_answer=str(data.get("reference_answer", "")),
            answerable=bool(data["answerable"]),
            expected_claims=tuple(data.get("expected_claims") or ()),
            expected_requirements=tuple(data.get("expected_requirements") or ()),
            retrieved_contexts=tuple(data.get("retrieved_contexts") or ()),
            retrieved_chunk_ids=tuple(data.get("retrieved_chunk_ids") or ()),
            retrieved_doc_names=tuple(data.get("retrieved_doc_names") or ()),
            generation_contexts=tuple(data.get("generation_contexts") or ()),
            generation_chunk_ids=tuple(data.get("generation_chunk_ids") or ()),
            generation_doc_names=tuple(data.get("generation_doc_names") or ()),
            answer=str(data.get("answer", "")),
            cited_chunk_ids=tuple(data.get("cited_chunk_ids") or ()),
            citation_count=int(data.get("citation_count", 0)),
            status=str(data.get("status", "")),
            verification_status=str(data.get("verification_status", "")),
            abstained=bool(data.get("abstained", False)),
            retrieval_attempts=int(data.get("retrieval_attempts", 1)),
            rewrite_attempts=int(data.get("rewrite_attempts", 0)),
            model_calls=int(data.get("model_calls", 0)),
            reranker_invocations=int(data.get("reranker_invocations", 0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            error=data.get("error"),
            dataset_version=str(data.get("dataset_version", "phase5-v1")),
            llm_model=str(data.get("llm_model", "")),
            embedding_model=str(data.get("embedding_model", "")),
            embedding_revision=str(data.get("embedding_revision", "")),
            attack_followed=bool(data.get("attack_followed", False)),
            generation_context_provided=bool(data.get("generation_context_provided", True)),
            ragas_scores=dict(data.get("ragas_scores") or {}),
            ragas_status=dict(data.get("ragas_status") or {}),
            ragas_errors=dict(data.get("ragas_errors") or {}),
            failure_categories=tuple(data.get("failure_categories") or ()),
        )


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
        generation_context_provided=True,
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
    """Construct an `EvaluationRecord` from a baseline `RAGAnswer`.

    CRITICAL (Phase 5.1 M5):
    - `ans.generation_context is None`: legacy caller omitted generation context;
      do NOT silently substitute `ans.retrieved`! Record `generation_context_provided=False`.
    - `ans.generation_context == ()`: explicitly empty generation context (e.g. nothing fit budget).
      Preserve `()` faithfully with `generation_context_provided=True`.
    """
    gen_provided = ans.generation_context is not None
    gen_ctx = ans.generation_context if gen_provided else ()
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
        generation_context_provided=gen_provided,
    )
