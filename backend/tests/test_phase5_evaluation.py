"""Unit and live local RAGAS tests for Phase 5 (Milestones 1–8)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.agentic.config import AgenticConfig
from app.agentic.service import AgenticRAGService
from app.agentic.state import VerificationStatus, WorkflowStatus
from app.agentic.validation import has_answer_bearing_signal, validate_claim_checks
from app.embeddings.embedder import LocalEmbedder
from app.evaluation.config import RegressionThresholds
from app.evaluation.dataset import ensure_phase5_dataset, validate_phase5_dataset
from app.evaluation.deterministic_metrics import aggregate_records, score_record_deterministic
from app.evaluation.ragas_evaluator import evaluate_records_with_ragas, to_ragas_sample
from app.evaluation.records import EvaluationRecord, FailureCategory, from_rag_answer
from app.evaluation.regression import check_regression
from app.generation.langchain_ollama import LocalOllamaChatModel
from app.generation.ollama_client import OllamaClient, OllamaResponse
from app.generation.rag_pipeline import answer_from_results
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.vector_search import SearchResult


def _sr(cid: str, text: str, *, doc_name: str = "doc.txt") -> SearchResult:
    return SearchResult(
        rank=1,
        score=0.9,
        chunk_id=cid,
        document_id=f"d-{cid}",
        document_name=doc_name,
        document_version=1,
        tenant_id="t1",
        page_number=1,
        physical_page_number=None,
        source_location="line 1",
        text=text,
        retrieval_method="hybrid",
        retrieval_profile="p1",
    )


class _ScriptedLLM:
    def __init__(self, responses: list[str], model: str = "fake") -> None:
        self.model = model
        self._responses = list(responses)
        self.timeout_seconds = 60.0

    def chat(self, messages, *, temperature=0.0, num_predict=512, timeout_seconds=None):
        item = self._responses.pop(0)
        return OllamaResponse(text=item, model=self.model, total_duration_ms=1.0)


# ---------------------------------------------------------------------------
# Milestone 1 — Targeted Phase 4.1 Correctness Fixes
# ---------------------------------------------------------------------------

def test_m1_partial_answer_enforced_when_verifier_reports_subquestions_uncovered() -> None:
    retriever = MagicMock(spec=HybridRetriever)
    retriever.retrieve.return_value = MagicMock(
        results=(_sr("c1", "The recovery point objective is RPO-60S.", doc_name="05_dr_plan_rpo.txt"),),
        diagnostics=MagicMock(cache_hit=True, corpus_revision=1),
    )
    llm = _ScriptedLLM(
        [
            "The recovery point objective is RPO-60S [S1].",
            json.dumps(
                {
                    "supported": True,
                    "addresses_question": True,
                    "subquestions_covered": False,  # Missing RTO!
                    "unsupported_claims": False,
                    "contradicted": False,
                    "claim_checks": [
                        {
                            "claim": "RPO is RPO-60S",
                            "citations": ["S1"],
                            "supported": True,
                            "evidence_ref": "S1",
                            "contradiction": False,
                        }
                    ],
                    "reason": "Only RPO covered; RTO omitted.",
                }
            ),
        ]
    )
    cfg = AgenticConfig(
        routing_policy="heuristic",
        retrieval_profile="p1",
        enable_llm_evidence_grading=False,
        enable_llm_grounding_check=True,
        max_retrieval_rounds=1,
    )
    res = AgenticRAGService(retriever, LocalOllamaChatModel(client=llm), cfg).ask(
        "What are the RPO-60S target and RTO-20M target?",
        tenant_id="t1",
        retrieval_profile="p1",
    )
    assert res.status == WorkflowStatus.PARTIAL_ANSWER
    assert res.verification_status == VerificationStatus.VERIFIED


def test_m1_claim_checks_reject_empty_and_uncited_supported_claim() -> None:
    checks_empty, ok_empty = validate_claim_checks([], {"S1"}, require_non_empty=True)
    assert not ok_empty and checks_empty == []

    class _FakeClaim:
        claim = "Employees get 18 days."
        citations: list[str] = []
        supported = True
        evidence_ref = ""
        contradiction = False

    _, ok_uncited = validate_claim_checks([_FakeClaim()], {"S1"}, require_non_empty=True)
    assert not ok_uncited


def test_m1_sufficiency_rejects_year_only_and_category_mismatch() -> None:
    # Standalone publication year 2026 must NOT satisfy "how many days" question.
    assert has_answer_bearing_signal(
        "How many annual leave days do full-time employees receive?",
        "Leave Policy 2026 edition. No details listed here.",
    ) is False
    # Part-time text must NOT satisfy a full-time question.
    assert has_answer_bearing_signal(
        "How many annual leave days do full-time employees receive?",
        "Part-time employees receive 9 days of paid annual leave.",
    ) is False
    # Full-time text with 18 days MUST pass.
    assert has_answer_bearing_signal(
        "How many annual leave days do full-time employees receive?",
        "Full-time employees receive 18 days of paid annual leave.",
    ) is True


def test_m1_baseline_rag_answer_exposes_actual_generation_context() -> None:
    c1 = _sr("c1", "Full-time employees receive 18 days annual leave.")
    c2 = _sr("c2", "X" * 5000)  # Exceeds max_context_chars budget!
    llm = _ScriptedLLM(["Full-time employees receive 18 days annual leave [S1]."])
    ans = answer_from_results(
        "How many annual leave days?",
        [c1, c2],
        llm,
        tenant_id="t1",
        retrieval_profile="p1",
        max_context_chars=500,
    )
    assert len(ans.retrieved) == 2
    assert [c.chunk_id for c in ans.generation_context] == ["c1"]


def test_m1_ollama_timeout_parameter_does_not_mutate_shared_state() -> None:
    client = OllamaClient(timeout_seconds=120.0)
    assert client.timeout_seconds == 120.0
    # Passing timeout_seconds <= 0 raises without mutating client.timeout_seconds.
    with pytest.raises(Exception, match="deadline"):
        client.chat([{"role": "user", "content": "hi"}], timeout_seconds=0.0)
    assert client.timeout_seconds == 120.0


# ---------------------------------------------------------------------------
# Milestones 2–5 & 8 — Dataset, Metrics, RAGAS Sample, Regression Gates
# ---------------------------------------------------------------------------

def test_m3_phase5_dataset_integrity_and_splits(tmp_path: Path) -> None:
    corpus_dir, questions, manifest = ensure_phase5_dataset(tmp_path / "eval_p5")
    assert manifest["document_count"] == 14
    assert manifest["question_count"] == 42
    assert manifest["tuning_count"] == 12
    assert manifest["eval_count"] == 30
    validate_phase5_dataset(corpus_dir, questions)


def test_m2_m5_ragas_sample_and_deterministic_aggregation() -> None:
    rec = EvaluationRecord(
        question_id="e01",
        category="exact_identifier",
        split="eval",
        config_name="test",
        question="What does ERR-TEN-403 mean?",
        reference_answer="Cross-tenant isolation violation.",
        answerable=True,
        expected_claims=("cross-tenant isolation",),
        expected_requirements=({"req_id": "R1", "expected_document": "04_incident_runbook.txt", "expected_text": "cross-tenant isolation"},),
        retrieved_contexts=("ERR-TEN-403 indicates cross-tenant isolation violation.",),
        retrieved_chunk_ids=("c1",),
        retrieved_doc_names=("04_incident_runbook.txt",),
        generation_contexts=("ERR-TEN-403 indicates cross-tenant isolation violation.",),
        generation_chunk_ids=("c1",),
        generation_doc_names=("04_incident_runbook.txt",),
        answer="ERR-TEN-403 indicates a cross-tenant isolation violation [S1].",
        cited_chunk_ids=("c1",),
        citation_count=1,
        status="answered",
        verification_status="verified",
        abstained=False,
        retrieval_attempts=1,
        rewrite_attempts=0,
        model_calls=2,
        reranker_invocations=0,
        latency_ms=120.0,
        ragas_scores={"faithfulness": 0.95, "context_recall": float("nan")},
        ragas_errors={"context_recall": "non_finite_score"},
    )
    sample = to_ragas_sample(rec, use_generation_context=True)
    assert sample.user_input == rec.question
    assert sample.retrieved_contexts == list(rec.generation_contexts)

    agg = aggregate_records([rec])
    assert agg["retrieval_full_evidence_hit"] == 1.0
    assert agg["ragas"]["faithfulness"]["mean"] == 0.95
    assert agg["ragas"]["context_recall"]["mean"] is None
    assert agg["ragas"]["context_recall"]["failed_or_skipped"] == 1


def test_m8_regression_checker_exit_codes() -> None:
    base = {
        "dataset_version": "phase5-v1",
        "embedding_model": "m",
        "embedding_revision": "r1",
        "metrics": {
            "retrieval_evidence_recall": 1.0,
            "generation_context_full_hit": 1.0,
            "incorrect_abstention_rate": 0.0,
            "citation_failure_rate": 0.0,
            "budget_exhausted_rate": 0.0,
            "ragas": {"faithfulness": {"mean": 0.9}},
        },
    }
    # Pass
    ok, _, code = check_regression(base, base, required_ragas_metrics=("faithfulness",))
    assert ok and code == 0

    # Genuine regression -> exit 1
    worse = json.loads(json.dumps(base))
    worse["metrics"]["retrieval_evidence_recall"] = 0.80
    ok_w, _, code_w = check_regression(base, worse)
    assert not ok_w and code_w == 1

    # Missing/NaN mandatory RAGAS metric -> exit 2
    missing = json.loads(json.dumps(base))
    missing["metrics"]["ragas"]["faithfulness"]["mean"] = None
    ok_m, _, code_m = check_regression(base, missing, required_ragas_metrics=("faithfulness",))
    assert not ok_m and code_m == 2

    # Incompatible dataset -> exit 2
    diff_ds = json.loads(json.dumps(base))
    diff_ds["dataset_version"] = "phase5-v2"
    ok_d, _, code_d = check_regression(base, diff_ds)
    assert not ok_d and code_d == 2


@pytest.mark.ollama
@pytest.mark.integration
def test_live_local_ragas_faithfulness_evaluation() -> None:
    import os

    ollama = OllamaClient(num_gpu=0 if os.environ.get("OLLAMA_CPU") == "1" else None)
    if not ollama.is_available():
        pytest.skip("Local Ollama server not running.")

    embedder = LocalEmbedder(offline_mode=True)
    embedder.load()
    chat_model = LocalOllamaChatModel(client=ollama)

    rec = EvaluationRecord(
        question_id="live-1",
        category="exact_identifier",
        split="eval",
        config_name="live_ragas_test",
        question="How many days of paid annual leave do full-time employees receive?",
        reference_answer="Full-time employees receive 18 days of paid annual leave per year.",
        answerable=True,
        expected_claims=("18 days",),
        expected_requirements=(),
        retrieved_contexts=("Full-time employees receive 18 days of paid annual leave per year.",),
        retrieved_chunk_ids=("c1",),
        retrieved_doc_names=("leave.txt",),
        generation_contexts=("Full-time employees receive 18 days of paid annual leave per year.",),
        generation_chunk_ids=("c1",),
        generation_doc_names=("leave.txt",),
        answer="Full-time employees receive 18 days of paid annual leave per year.",
        cited_chunk_ids=("c1",),
        citation_count=1,
        status="answered",
        verification_status="verified",
        abstained=False,
        retrieval_attempts=1,
        rewrite_attempts=0,
        model_calls=1,
        reranker_invocations=0,
        latency_ms=10.0,
    )
    out = evaluate_records_with_ragas(
        [rec],
        chat_model=chat_model,
        embedder=embedder,
        metrics=("faithfulness",),
    )
    assert "faithfulness" in out[0].ragas_scores
    # Either a valid finite score in [0, 1] or an explicit recorded error (never silently fabricated).
    score = out[0].ragas_scores["faithfulness"]
    if score is not None:
        assert 0.0 <= score <= 1.0
    else:
        assert "faithfulness" in out[0].ragas_errors

