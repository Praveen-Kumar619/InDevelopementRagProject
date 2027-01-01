"""Evaluation dashboard endpoints reading & normalizing genuine historical artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends

from app.api.dependencies import AppContainer, get_container, get_current_context
from app.security.context import SecurityContext

router = APIRouter(prefix="/evaluations", tags=["evaluations"])


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _normalize_retrieval(raw: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not raw:
        return {}
    block = raw.get("tier1_retrieval_all_eval") or raw.get("tier1_retrieval") or {}
    out: dict[str, dict[str, Any]] = {}
    for mode, stats in block.items():
        if not isinstance(stats, dict):
            continue
        out[mode] = {
            "answerable_queries": stats.get("answerable_queries"),
            "recall_at_5": stats.get("evidence_recall_at_5", stats.get("recall_at_5")),
            "full_multi_evidence_hit_at_5": stats.get("full_multi_evidence_hit_at_5"),
            "mrr_at_5": stats.get("doc_mrr_at_5", stats.get("mrr_at_5")),
            "mean_latency_ms": stats.get("mean_retrieval_ms", stats.get("mean_latency_ms")),
        }
    return out


def _normalize_ragas(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {"available": False, "metrics": {}}
    e2e = raw.get("tier2_3_e2e_ragas") or {}
    cfg_block = e2e.get("B_hybrid_rerank_rag") or (next(iter(e2e.values()), {}) if e2e else {})
    ragas_block = cfg_block.get("ragas") or {}
    metrics: dict[str, dict[str, Any]] = {}
    for name, m in ragas_block.items():
        if not isinstance(m, dict):
            continue
        metrics[name] = {
            "mean": m.get("mean"),
            "total_samples": m.get("total_samples", m.get("denominator")),
            "applicable_count": m.get("applicable_count", m.get("evaluated")),
            "evaluated_count": m.get("evaluated_count", m.get("evaluated")),
            "inapplicable_count": m.get("inapplicable_count"),
            "execution_failure_count": m.get("execution_failure_count", 0),
            "coverage_rate": m.get("coverage_rate"),
        }
    return {
        "available": bool(metrics),
        "dataset_version": raw.get("dataset_version"),
        "subset_ids": raw.get("tier2_3_subset_ids", []),
        "metrics": metrics,
        "shared_model_bias_note": (raw.get("models") or {}).get("shared_model_bias_note"),
    }


@router.get("/summary")
def get_evaluation_summary(
    _ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    docs = container.settings.docs_dir
    p5 = _load_json_safe(docs / "phase5_benchmark_results.json")
    p51 = _load_json_safe(docs / "phase5_1_candidate" / "benchmark_results.json")
    p81 = _load_json_safe(docs / "phase8_1_bench" / "phase8_benchmark_results.json")
    approved_exists = (docs / "phase5_1_approved_baseline.json").is_file()
    return {
        "historical_label": "Synthetic historical benchmark artifacts (not production-scale guarantees).",
        "approved_modern_baseline_present": approved_exists,
        "regression_gate_status": (
            "baseline_available" if approved_exists else "blocked_missing_approved_baseline"
        ),
        "regression_gate_message": (
            "Approved modern evaluation baseline is present."
            if approved_exists
            else "Blocked — approved modern evaluation baseline required."
        ),
        "phase5_historical": {
            "available": p5 is not None,
            "dataset_version": (p5 or {}).get("dataset_version"),
            "tier1_retrieval": _normalize_retrieval(p5),
            "tier2_3_e2e_ragas": (p5 or {}).get("tier2_3_e2e_ragas"),
        },
        "phase5_1_smoke": _normalize_ragas(p51),
        "phase8_1_benchmark": {
            "available": p81 is not None,
            "synthetic": True,
            "scope": "component_level_isolated_schema",
            "num_docs": (p81 or {}).get("num_docs"),
            "num_queries": (p81 or {}).get("num_queries"),
            "timestamp_utc": (p81 or {}).get("timestamp_utc"),
            "ingestion_checkpoints": (p81 or {}).get("ingestion_checkpoints", []),
            "retrieval_ablation": (p81 or {}).get("retrieval_ablation", {}),
            "concurrent_retrieval_load": (p81 or {}).get("concurrent_retrieval_load", []),
        },
    }


@router.get("/runs")
def list_evaluation_runs(
    _ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> list[dict[str, Any]]:
    docs = container.settings.docs_dir
    candidates = [
        ("phase5_historical", docs / "phase5_benchmark_results.json", "legacy"),
        ("phase5_1_smoke", docs / "phase5_1_candidate" / "benchmark_results.json", "modern_candidate"),
    ]
    return [
        {"run_id": run_id, "kind": kind, "artifact_name": path.name, "available": True}
        for run_id, path, kind in candidates
        if path.is_file()
    ]


@router.get("/regression-status")
def get_regression_status(
    _ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    docs = container.settings.docs_dir
    approved = docs / "phase5_1_approved_baseline.json"
    legacy = docs / "phase5_regression_baseline.json"
    return {
        "modern_baseline_path": "docs/phase5_1_approved_baseline.json",
        "modern_baseline_approved": approved.is_file(),
        "legacy_baseline_present": legacy.is_file(),
        "status": "baseline_available" if approved.is_file() else "blocked_missing_approved_baseline",
        "gate_behavior": "fail_closed_exit_2_when_missing",
        "note": (
            "Approved modern baseline is present."
            if approved.is_file()
            else "Blocked — approved modern evaluation baseline required."
        ),
    }
