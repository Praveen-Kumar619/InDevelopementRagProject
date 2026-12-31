"""Automated evaluation regression checker with explicit CI exit codes (Phase 5 M8)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.evaluation.config import RegressionThresholds


@dataclass(frozen=True)
class RegressionIssue:
    metric: str
    severity: str  # "regression" | "incompatible" | "missing_metric"
    baseline_value: Any
    candidate_value: Any
    message: str


def _is_valid_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def check_regression(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    thresholds: RegressionThresholds | None = None,
    *,
    required_ragas_metrics: tuple[str, ...] = (),
) -> tuple[bool, list[RegressionIssue], int]:
    """Compare `candidate` summary against `baseline` summary.

    Returns `(passed, issues, exit_code)`:
    - `exit_code = 0`: passed all regression gates
    - `exit_code = 1`: genuine metric regression detected
    - `exit_code = 2`: incompatible configuration/dataset or missing/NaN mandatory metric
    """
    th = thresholds or RegressionThresholds()
    issues: list[RegressionIssue] = []

    # 1. Compatibility checks
    for key in ("dataset_version", "embedding_model", "embedding_revision"):
        b_val = baseline.get(key)
        c_val = candidate.get(key)
        if b_val and c_val and b_val != c_val:
            issues.append(
                RegressionIssue(
                    metric=key,
                    severity="incompatible",
                    baseline_value=b_val,
                    candidate_value=c_val,
                    message=f"Incompatible {key}: baseline='{b_val}' vs candidate='{c_val}'.",
                )
            )

    b_m = baseline.get("metrics", baseline)
    c_m = candidate.get("metrics", candidate)

    # 2. Lower-is-worse (drop) checks
    drop_checks = (
        ("retrieval_evidence_recall", th.max_evidence_recall_drop),
        ("generation_context_full_hit", th.max_multi_evidence_coverage_drop),
    )
    for name, max_drop in drop_checks:
        bv, cv = b_m.get(name), c_m.get(name)
        if not _is_valid_num(bv) or not _is_valid_num(cv):
            issues.append(
                RegressionIssue(
                    metric=name,
                    severity="missing_metric",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"Missing or non-finite mandatory metric '{name}'.",
                )
            )
            continue
        if (float(bv) - float(cv)) > max_drop:
            issues.append(
                RegressionIssue(
                    metric=name,
                    severity="regression",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"'{name}' dropped by {float(bv) - float(cv):.4f} (allowed {max_drop:.4f}).",
                )
            )

    # 3. Higher-is-worse (increase) checks
    inc_checks = (
        ("incorrect_abstention_rate", th.max_incorrect_abstention_increase),
        ("citation_failure_rate", th.max_citation_failure_increase),
        ("budget_exhausted_rate", th.max_budget_exhaustion_increase),
    )
    for name, max_inc in inc_checks:
        bv, cv = b_m.get(name), c_m.get(name)
        if not _is_valid_num(bv) or not _is_valid_num(cv):
            issues.append(
                RegressionIssue(
                    metric=name,
                    severity="missing_metric",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"Missing or non-finite mandatory metric '{name}'.",
                )
            )
            continue
        if (float(cv) - float(bv)) > max_inc:
            issues.append(
                RegressionIssue(
                    metric=name,
                    severity="regression",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"'{name}' increased by {float(cv) - float(bv):.4f} (allowed {max_inc:.4f}).",
                )
            )

    # 4. RAGAS metric checks (missing/NaN required metric MUST NOT silently pass!)
    b_ragas = b_m.get("ragas") or {}
    c_ragas = c_m.get("ragas") or {}
    ragas_limits = {
        "faithfulness": th.max_faithfulness_drop,
        "context_precision": th.max_context_precision_drop,
        "context_recall": th.max_context_recall_drop,
    }
    for m_name in required_ragas_metrics:
        bv = (b_ragas.get(m_name) or {}).get("mean")
        cv = (c_ragas.get(m_name) or {}).get("mean")
        if not _is_valid_num(bv) or not _is_valid_num(cv):
            issues.append(
                RegressionIssue(
                    metric=f"ragas.{m_name}",
                    severity="missing_metric",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"Missing or non-finite required RAGAS metric '{m_name}'.",
                )
            )
            continue
        allowed = ragas_limits.get(m_name, 0.08)
        if (float(bv) - float(cv)) > allowed:
            issues.append(
                RegressionIssue(
                    metric=f"ragas.{m_name}",
                    severity="regression",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"RAGAS '{m_name}' dropped by {float(bv) - float(cv):.4f} (allowed {allowed:.4f}).",
                )
            )

    if any(i.severity in ("incompatible", "missing_metric") for i in issues):
        return False, issues, 2
    if any(i.severity == "regression" for i in issues):
        return False, issues, 1
    return True, issues, 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare candidate evaluation JSON against baseline.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--require-ragas", nargs="*", default=[])
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    passed, issues, code = check_regression(
        baseline,
        candidate,
        required_ragas_metrics=tuple(args.require_ragas),
    )
    print(f"Regression gate: {'PASS' if passed else 'FAIL'} (exit={code})")
    for i in issues:
        print(f"  [{i.severity.upper()}] {i.metric}: {i.message}")
    sys.exit(code)


if __name__ == "__main__":
    main()

