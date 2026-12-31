"""Comprehensive tests for Phase 5.1 evaluation hardening (Milestones 1–8)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agentic.validation import heuristic_grade_candidates
from app.evaluation.baseline import promote_baseline
from app.evaluation.deterministic_metrics import aggregate_records
from app.evaluation.ragas_evaluator import _clean_score, classify_metric_applicability
from app.evaluation.records import EvaluationRecord, from_rag_answer
from app.evaluation.regression import check_regression, normalize_artifact
from app.evaluation.runner import load_or_init_checkpoint, save_checkpoint
from app.generation.rag_pipeline import AnswerStatus, RAGAnswer
from app.retrieval.vector_search import SearchResult


def _sr(cid: str, text: str) -> SearchResult:
    return SearchResult(
        rank=1,
        score=0.9,
        chunk_id=cid,
        document_id=f"doc-{cid}",
        document_name="doc.txt",
        document_version=1,
        tenant_id="t1",
        page_number=1,
        physical_page_number=None,
        source_location="line 1",
        text=text,
        retrieval_method="hybrid",
        retrieval_profile="p1",
    )


def _rec(**overrides) -> EvaluationRecord:
    base = dict(
        question_id="q1",
        category="factual",
        split="eval",
        config_name="B_hybrid_rerank_rag",
        question="What is X?",
        reference_answer="X is 10.",
        answerable=True,
        expected_claims=("10",),
        expected_requirements=({"req_id": "R1", "expected_document": "doc.txt", "expected_text": "10"},),
        retrieved_contexts=("X is 10.",),
        retrieved_chunk_ids=("c1",),
        retrieved_doc_names=("doc.txt",),
        generation_contexts=("X is 10.",),
        generation_chunk_ids=("c1",),
        generation_doc_names=("doc.txt",),
        answer="X is 10 [S1].",
        cited_chunk_ids=("c1",),
        citation_count=1,
        status="answered",
        verification_status="verified",
        abstained=False,
        retrieval_attempts=1,
        rewrite_attempts=0,
        model_calls=1,
        reranker_invocations=1,
        latency_ms=100.0,
    )
    base.update(overrides)
    return EvaluationRecord(**base)


# ---------------------------------------------------------------------------
# Milestone 1 & 2 — Regression Checker Normalization & Baseline Promotion
# ---------------------------------------------------------------------------

def test_m1_normalize_real_phase5_artifacts_and_exit_codes() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    baseline = json.loads((repo_root / "docs" / "phase5_regression_baseline.json").read_text(encoding="utf-8"))
    candidate = json.loads((repo_root / "docs" / "phase5_benchmark_results.json").read_text(encoding="utf-8"))

    # Multi-config artifact without --config MUST fail loudly.
    with pytest.raises(ValueError, match="multiple configurations"):
        normalize_artifact(candidate)

    # Matching config B passes with exit code 0!
    ok, _, code = check_regression(
        baseline,
        candidate,
        config_name="B_hybrid_rerank_rag",
        required_ragas_metrics=("faithfulness", "context_recall"),
    )
    assert ok and code == 0

    # Wrong config D vs baseline B MUST return exit code 2 (incompatible).
    ok_d, _, code_d = check_regression(
        baseline,
        candidate,
        config_name="D_full_agentic",
    )
    assert not ok_d and code_d == 2

    # Coverage drop fails even when mean score stays 1.0!
    low_cov = json.loads(json.dumps(baseline))
    low_cov["metrics"]["ragas"]["faithfulness"]["coverage_rate"] = 0.50
    base_with_cov = json.loads(json.dumps(baseline))
    base_with_cov["metrics"]["ragas"]["faithfulness"]["coverage_rate"] = 1.0
    ok_cov, issues_cov, code_cov = check_regression(
        base_with_cov, low_cov, required_ragas_metrics=("faithfulness",)
    )
    assert not ok_cov and code_cov == 1
    assert any("coverage_rate" in i.metric for i in issues_cov)


def test_m2_explicit_baseline_promotion_writes_atomically(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cand = repo_root / "docs" / "phase5_benchmark_results.json"
    out = tmp_path / "approved_baseline.json"
    doc = promote_baseline(cand, out, config_name="B_hybrid_rerank_rag", note="approved")
    assert out.is_file()
    assert doc["schema_version"] == "phase5.1-v1"
    assert doc["config_name"] == "B_hybrid_rerank_rag"


# ---------------------------------------------------------------------------
# Milestone 3 & 4 — Metric-Specific Applicability, Zero Scores & Denominators
# ---------------------------------------------------------------------------

def test_m3_m4_metric_applicability_and_valid_zero_scores() -> None:
    assert _clean_score(0.0) == (0.0, None)
    assert _clean_score(float("nan"))[0] is None

    # Answerable question where generator INCORRECTLY abstained:
    # - faithfulness / answer_relevancy: inapplicable (no substantive answer)
    # - context_precision / context_recall: STILL APPLICABLE!
    abst_ans = _rec(answer="", abstained=True, status="insufficient_evidence")
    assert classify_metric_applicability(abst_ans, "faithfulness")[0] is False
    assert classify_metric_applicability(abst_ans, "answer_relevancy")[0] is False
    assert classify_metric_applicability(abst_ans, "context_precision")[0] is True
    assert classify_metric_applicability(abst_ans, "context_recall")[0] is True

    # Unsupported question: all 4 RAGAS metrics inapplicable (tracked deterministically).
    unsup = _rec(answerable=False, abstained=True, answer="", reference_answer="")
    for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        assert classify_metric_applicability(unsup, m)[0] is False

    # Aggregation reports explicit denominators and preserves 0.0 mean!
    r_zero = _rec(
        ragas_scores={"faithfulness": 0.0},
        ragas_status={"faithfulness": "evaluated"},
    )
    r_inapp = _rec(
        question_id="q2",
        answerable=False,
        abstained=True,
        ragas_scores={"faithfulness": None},
        ragas_status={"faithfulness": "inapplicable"},
    )
    agg = aggregate_records([r_zero, r_inapp])
    f = agg["ragas"]["faithfulness"]
    assert f["mean"] == 0.0
    assert f["total_samples"] == 2
    assert f["applicable_count"] == 1
    assert f["evaluated_count"] == 1
    assert f["inapplicable_count"] == 1
    assert f["coverage_rate"] == 1.0


# ---------------------------------------------------------------------------
# Milestone 5 — Generation Context Accounting (None vs () vs Subset)
# ---------------------------------------------------------------------------

def test_m5_generation_context_none_vs_empty_vs_partial() -> None:
    c1, c2 = _sr("c1", "A"), _sr("c2", "B")

    # Legacy caller: generation_context=None -> MUST NOT silently copy retrieved!
    legacy = RAGAnswer(
        query="q", answer="a", status=AnswerStatus.ANSWERED, abstained=False,
        citations=(), unknown_citations=(), retrieved=(c1, c2), model="m",
        retrieval_ms=1.0, generation_ms=1.0, generation_context=None,
    )
    r_legacy = from_rag_answer(
        legacy, question_id="q1", category="c", split="eval", config_name="B",
        reference_answer="", answerable=True, expected_claims=(), expected_requirements=(),
        dataset_version="phase5-v1", embedding_model="e", embedding_revision="r",
    )
    assert r_legacy.generation_context_provided is False
    assert r_legacy.generation_contexts == ()
    assert len(r_legacy.retrieved_contexts) == 2

    # Explicitly empty generation_context=() -> preserved as empty with provided=True!
    empty_ctx = RAGAnswer(
        query="q", answer="a", status=AnswerStatus.INSUFFICIENT_EVIDENCE, abstained=True,
        citations=(), unknown_citations=(), retrieved=(c1, c2), model="m",
        retrieval_ms=1.0, generation_ms=1.0, generation_context=(),
    )
    r_empty = from_rag_answer(
        empty_ctx, question_id="q2", category="c", split="eval", config_name="B",
        reference_answer="", answerable=True, expected_claims=(), expected_requirements=(),
        dataset_version="phase5-v1", embedding_model="e", embedding_revision="r",
    )
    assert r_empty.generation_context_provided is True
    assert r_empty.generation_contexts == ()
    assert len(r_empty.retrieved_contexts) == 2


# ---------------------------------------------------------------------------
# Milestone 6 — Atomic Checkpoint & Resume Lifecycle
# ---------------------------------------------------------------------------

def test_m6_checkpoint_resume_mismatch_and_corruption(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoint.json"
    rec = _rec()
    save_checkpoint(ckpt, fingerprint="fp-1", identity={"a": 1}, records={"B:q1": rec})

    loaded, resumed = load_or_init_checkpoint(ckpt, fingerprint="fp-1", resume=True)
    assert resumed is True
    assert "B:q1" in loaded and loaded["B:q1"].question_id == "q1"

    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        load_or_init_checkpoint(ckpt, fingerprint="fp-DIFFERENT", resume=True)

    ckpt.write_text("{corrupted json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted evaluation checkpoint"):
        load_or_init_checkpoint(ckpt, fingerprint="fp-1", resume=True)


# ---------------------------------------------------------------------------
# Milestone 8 — Targeted Failure Fixture (singular/plural matching)
# ---------------------------------------------------------------------------

def test_m8_heuristic_grader_retains_singular_plural_receipt_chunk() -> None:
    cands = [
        _sr("c1", "Receipts are mandatory for any business expense exceeding 25 EUR."),
    ]
    graded, _, _, _, _ = heuristic_grade_candidates(
        "When is a receipt needed for business spending?",
        ["When is a receipt needed for business spending?"],
        cands,
    )
    assert graded[0]["label"] != "irrelevant"

