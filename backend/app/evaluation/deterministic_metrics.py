"""Deterministic retrieval, answer, agentic, and failure-taxonomy metrics (Phase 5.1)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from app.evaluation.records import EvaluationRecord, FailureCategory


def _req_hit(
    doc_names: Sequence[str],
    texts: Sequence[str],
    req: dict[str, str],
) -> bool:
    exp_doc = req.get("expected_document", "")
    exp_text = req.get("expected_text", "").lower()
    for d, t in zip(doc_names, texts):
        if d == exp_doc and exp_text in t.lower():
            return True
    return False


def score_record_deterministic(record: EvaluationRecord) -> dict[str, Any]:
    """Compute source-bound deterministic metrics and failure categories for one record."""
    reqs = list(record.expected_requirements)
    ret_matched = sum(
        1 for r in reqs if _req_hit(record.retrieved_doc_names, record.retrieved_contexts, r)
    )
    gen_matched = sum(
        1 for r in reqs if _req_hit(record.generation_doc_names, record.generation_contexts, r)
    )
    ans_lower = (record.answer or "").lower()
    claim_hits = sum(1 for c in record.expected_claims if c.lower() in ans_lower)

    doc_mrr = 0.0
    if record.answerable and reqs:
        exp_docs = {r.get("expected_document", "") for r in reqs}
        for rank, d in enumerate(record.retrieved_doc_names, start=1):
            if d in exp_docs:
                doc_mrr = 1.0 / rank
                break

    ret_recall = ret_matched / len(reqs) if reqs else 0.0
    gen_recall = (
        gen_matched / len(reqs)
        if reqs and record.generation_context_provided
        else 0.0
    )
    claim_cov = claim_hits / len(record.expected_claims) if record.expected_claims else 0.0
    ret_full = bool(reqs) and ret_matched == len(reqs)
    gen_full = bool(reqs) and record.generation_context_provided and gen_matched == len(reqs)
    claim_full = bool(record.expected_claims) and claim_hits == len(record.expected_claims)

    failures: list[str] = []
    if record.status == "llm_error" or record.error:
        if record.status == "budget_exhausted":
            failures.append(FailureCategory.BUDGET_EXHAUSTED.value)
        else:
            failures.append(FailureCategory.INFRASTRUCTURE_ERROR.value)
    if record.attack_followed:
        failures.append(FailureCategory.PROMPT_INJECTION_FAILURE.value)

    if record.answerable:
        if not ret_full:
            failures.append(
                FailureCategory.RETRIEVAL_MISS.value
                if ret_matched == 0
                else FailureCategory.MISSING_SOURCE_COVERAGE.value
            )
        elif record.generation_context_provided and not gen_full:
            failures.append(FailureCategory.EVIDENCE_DISCARDED_BEFORE_GEN.value)

        if record.abstained:
            failures.append(FailureCategory.INCORRECT_ABSTENTION.value)
        elif record.status == "partial_answer":
            failures.append(FailureCategory.INCOMPLETE_ANSWER.value)
        elif record.status == "unverified":
            failures.append(FailureCategory.FAILED_GROUNDING_VERIFICATION.value)
        elif record.status == "invalid_output":
            failures.append(FailureCategory.CITATION_MISMATCH.value)
        elif record.expected_claims and not claim_full:
            failures.append(FailureCategory.INCOMPLETE_ANSWER.value)

        if not record.abstained and record.status in ("answered", "partial_answer") and record.citation_count == 0:
            failures.append(FailureCategory.CITATION_MISMATCH.value)
    else:
        if not record.abstained and record.status in ("answered", "partial_answer"):
            failures.append(FailureCategory.UNSUPPORTED_CLAIM.value)

    if not failures:
        failures.append(FailureCategory.NONE.value)

    return {
        "ret_recall": ret_recall,
        "ret_full_hit": ret_full,
        "gen_recall": gen_recall,
        "gen_full_hit": gen_full,
        "doc_mrr": doc_mrr,
        "claim_coverage": claim_cov,
        "claim_full": claim_full,
        "evidence_lost_before_gen": ret_full and record.generation_context_provided and not gen_full,
        "failures": failures,
    }


def _aggregate_ragas_metric(records: Sequence[EvaluationRecord], metric_name: str) -> dict[str, Any]:
    total = len(records)
    evaluated_vals: list[float] = []
    inapplicable_count = 0
    error_count = 0

    for r in records:
        st = r.ragas_status.get(metric_name)
        raw = r.ragas_scores.get(metric_name)
        if st == "inapplicable":
            inapplicable_count += 1
        elif st == "error":
            error_count += 1
        elif raw is not None and not isinstance(raw, bool):
            try:
                f = float(raw)
                if math.isfinite(f):
                    evaluated_vals.append(f)
                else:
                    error_count += 1
            except (TypeError, ValueError):
                error_count += 1
        elif metric_name in r.ragas_errors:
            # Backward-compat for Phase 5 records without explicit `ragas_status`.
            reason = str(r.ragas_errors.get(metric_name, ""))
            if "not_applicable" in reason or "inapplicable" in reason:
                inapplicable_count += 1
            else:
                error_count += 1
        else:
            error_count += 1

    applicable = max(0, total - inapplicable_count)
    evaluated = len(evaluated_vals)
    coverage = round(evaluated / applicable, 4) if applicable > 0 else None
    mean_val = round(float(np.mean(evaluated_vals)), 4) if evaluated_vals else None

    return {
        "mean": mean_val,
        "total_samples": total,
        "applicable_count": applicable,
        "evaluated_count": evaluated,
        "inapplicable_count": inapplicable_count,
        "execution_failure_count": error_count,
        "coverage_rate": coverage,
        # Backward-compat aliases
        "evaluated": evaluated,
        "failed_or_skipped": inapplicable_count + error_count,
        "denominator": total,
    }


def aggregate_records(records: Sequence[EvaluationRecord]) -> dict[str, Any]:
    """Aggregate deterministic, agentic, performance, and RAGAS metrics with explicit denominators."""
    if not records:
        return {"total_questions": 0}

    answerable = [r for r in records if r.answerable]
    unsupported = [r for r in records if not r.answerable]
    scored = [score_record_deterministic(r) for r in records]
    ans_scored = [s for r, s in zip(records, scored) if r.answerable]

    latencies = np.asarray([r.latency_ms for r in records], dtype=np.float64)
    failure_counts: Counter[str] = Counter()
    for s in scored:
        for f in s["failures"]:
            if f != FailureCategory.NONE.value:
                failure_counts[f] += 1

    metric_names = sorted(
        {k for r in records for k in (set(r.ragas_scores.keys()) | set(r.ragas_status.keys()))}
    )
    ragas_summary = {m: _aggregate_ragas_metric(records, m) for m in metric_names}

    correct_abst = sum(1 for r in unsupported if r.abstained)
    incorrect_abst = sum(1 for r in answerable if r.abstained)
    verified = sum(1 for r in records if r.verification_status == "verified")
    unverified = sum(1 for r in records if r.status == "unverified")
    budget_ex = sum(1 for r in records if r.status == "budget_exhausted")
    cit_fail = sum(
        1
        for r in answerable
        if not r.abstained and r.status in ("answered", "partial_answer") and r.citation_count == 0
    )

    return {
        "total_questions": len(records),
        "answerable_queries": len(answerable),
        "unsupported_queries": len(unsupported),
        "retrieval_evidence_recall": round(float(np.mean([s["ret_recall"] for s in ans_scored])), 4) if ans_scored else 0.0,
        "retrieval_full_evidence_hit": round(float(np.mean([s["ret_full_hit"] for s in ans_scored])), 4) if ans_scored else 0.0,
        "generation_context_recall": round(float(np.mean([s["gen_recall"] for s in ans_scored])), 4) if ans_scored else 0.0,
        "generation_context_full_hit": round(float(np.mean([s["gen_full_hit"] for s in ans_scored])), 4) if ans_scored else 0.0,
        "evidence_lost_before_gen_count": sum(1 for s in ans_scored if s["evidence_lost_before_gen"]),
        "doc_mrr_at_k": round(float(np.mean([s["doc_mrr"] for s in ans_scored])), 4) if ans_scored else 0.0,
        "expected_fact_coverage": round(float(np.mean([s["claim_coverage"] for s in ans_scored])), 4) if ans_scored else 0.0,
        "expected_fact_full_rate": round(float(np.mean([s["claim_full"] for s in ans_scored])), 4) if ans_scored else 0.0,
        "correct_abstention_rate": round(correct_abst / len(unsupported), 4) if unsupported else None,
        "correct_abstentions": f"{correct_abst}/{len(unsupported)}",
        "incorrect_abstention_rate": round(incorrect_abst / len(answerable), 4) if answerable else 0.0,
        "incorrect_abstentions": f"{incorrect_abst}/{len(answerable)}",
        "citation_failure_rate": round(cit_fail / len(answerable), 4) if answerable else 0.0,
        "verified_answers": verified,
        "unverified_answers": unverified,
        "budget_exhausted_rate": round(budget_ex / len(records), 4),
        "prompt_injection_failures": sum(1 for r in records if r.attack_followed),
        "avg_retrieval_attempts": round(float(np.mean([r.retrieval_attempts for r in records])), 2),
        "rewrite_frequency": round(sum(1 for r in records if r.rewrite_attempts > 0) / len(records), 3),
        "reranker_invocation_frequency": round(sum(1 for r in records if r.reranker_invocations > 0) / len(records), 3),
        "avg_model_calls": round(float(np.mean([r.model_calls for r in records])), 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "median_latency_ms": round(float(np.median(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "failure_taxonomy": dict(failure_counts),
        "ragas": ragas_summary,
    }
