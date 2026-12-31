"""Evaluation dashboard endpoints reading genuine historical artifacts (never fabricated)."""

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


@router.get("/summary")
def get_evaluation_summary(
    _ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    docs = container.settings.docs_dir
    p5 = _load_json_safe(docs / "phase5_benchmark_results.json")
    p51 = _load_json_safe(docs / "phase5_1_candidate" / "benchmark_results.json")
    approved_exists = (docs / "phase5_1_approved_baseline.json").is_file()
    return {
        "historical_label": "Synthetic benchmark artifacts (not production-scale guarantees).",
        "approved_modern_baseline_present": approved_exists,
        "regression_gate_status": "ready" if approved_exists else "blocked_missing_approved_baseline",
        "phase5_historical": {
            "available": p5 is not None,
            "tier1_retrieval": (p5 or {}).get("tier1_retrieval"),
            "tier2_3_e2e_ragas": (p5 or {}).get("tier2_3_e2e_ragas"),
        },
        "phase5_1_smoke": {
            "available": p51 is not None,
            "ragas_summary": (p51 or {}).get("tier2_3_e2e_ragas") or (p51 or {}).get("ragas_summary"),
            "metadata": (p51 or {}).get("metadata"),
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
    out: list[dict[str, Any]] = []
    for run_id, path, kind in candidates:
        if path.is_file():
            out.append(
                {
                    "run_id": run_id,
                    "kind": kind,
                    "artifact_name": path.name,
                    "available": True,
                }
            )
    return out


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
        "gate_behavior": "fail_closed_exit_2_when_missing",
        "note": (
            "Approved modern baseline is present."
            if approved.is_file()
            else "No modern Phase 5.1 baseline has been explicitly promoted yet. CI real-model gate fails closed."
        ),
    }

