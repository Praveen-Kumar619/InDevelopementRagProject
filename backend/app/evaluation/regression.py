"""Versioned regression artifact normalization & automated gating CLI (Phase 5.1 M1/M2)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.evaluation.config import EVAL_SCHEMA_VERSION, RegressionThresholds


@dataclass(frozen=True)
class RegressionIssue:
    metric: str
    severity: str  # "regression" | "incompatible" | "missing_metric" | "info"
    baseline_value: Any
    candidate_value: Any
    message: str


def _is_valid_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def normalize_artifact(
    raw: dict[str, Any],
    *,
    config_name: str | None = None,
) -> dict[str, Any]:
    """Normalize either a versioned regression artifact or a Phase 5 benchmark JSON.

    Never silently guesses between multiple configurations.
    """
    if not isinstance(raw, dict):
        raise ValueError("Evaluation artifact must be a JSON object.")

    # Format 1: Phase 5 / 5.1 full benchmark JSON with `tier2_3_e2e_ragas`.
    if "tier2_3_e2e_ragas" in raw and isinstance(raw["tier2_3_e2e_ragas"], dict):
        configs = raw["tier2_3_e2e_ragas"]
        if not configs:
            raise ValueError("Benchmark artifact contains empty 'tier2_3_e2e_ragas'.")
        if config_name is None:
            if len(configs) == 1:
                chosen = next(iter(configs.keys()))
            else:
                raise ValueError(
                    f"Artifact contains multiple configurations {sorted(configs.keys())}; "
                    "pass explicit --config <name>."
                )
        else:
            chosen = config_name
            if chosen not in configs:
                raise ValueError(
                    f"Configuration '{chosen}' not found in artifact (available: {sorted(configs.keys())})."
                )
        models = raw.get("models") or {}
        manifest = raw.get("dataset_manifest") or {}
        return {
            "schema_version": raw.get("schema_version", "phase5-legacy"),
            "dataset_version": raw.get("dataset_version"),
            "dataset_manifest_sha256": manifest.get("questions_sha256"),
            "split": raw.get("split", "eval"),
            "question_ids": raw.get("tier2_3_subset_ids"),
            "config_name": chosen,
            "embedding_model": models.get("embedding_model"),
            "embedding_revision": models.get("embedding_revision"),
            "reranker_model": models.get("reranker_model"),
            "reranker_revision": models.get("reranker_revision"),
            "llm_model": models.get("llm_model"),
            "judge_model": models.get("judge_model"),
            "hardware": raw.get("hardware") or {},
            "metrics": configs[chosen],
        }

    # Format 2: Single normalized regression baseline/candidate artifact.
    if "metrics" in raw and isinstance(raw["metrics"], dict):
        if config_name is not None and raw.get("config_name") and raw["config_name"] != config_name:
            raise ValueError(
                f"Artifact config_name='{raw['config_name']}' does not match requested --config='{config_name}'."
            )
        return {
            "schema_version": raw.get("schema_version", "phase5-legacy"),
            "dataset_version": raw.get("dataset_version"),
            "dataset_manifest_sha256": raw.get("dataset_manifest_sha256"),
            "split": raw.get("split", "eval"),
            "question_ids": raw.get("question_ids"),
            "config_name": raw.get("config_name"),
            "embedding_model": raw.get("embedding_model"),
            "embedding_revision": raw.get("embedding_revision"),
            "reranker_model": raw.get("reranker_model"),
            "reranker_revision": raw.get("reranker_revision"),
            "llm_model": raw.get("llm_model"),
            "judge_model": raw.get("judge_model"),
            "hardware": raw.get("hardware") or {},
            "metrics": raw["metrics"],
        }

    raise ValueError(
        "Unsupported artifact structure: expected 'metrics' object or 'tier2_3_e2e_ragas' map."
    )


def check_regression(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    thresholds: RegressionThresholds | None = None,
    *,
    config_name: str | None = None,
    required_ragas_metrics: tuple[str, ...] = (),
) -> tuple[bool, list[RegressionIssue], int]:
    """Compare normalized `candidate` against `baseline` with strict identity & coverage checks.

    Exit codes:
    - `0`: pass
    - `1`: meaningful metric or coverage regression detected
    - `2`: incompatible evaluation identity or invalid/missing artifact/metric
    """
    th = thresholds or RegressionThresholds()
    issues: list[RegressionIssue] = []

    try:
        b = normalize_artifact(baseline, config_name=config_name)
        c = normalize_artifact(candidate, config_name=config_name or b.get("config_name"))
    except ValueError as err:
        return (
            False,
            [RegressionIssue("artifact_schema", "incompatible", None, None, str(err))],
            2,
        )

    # 1. Identity & comparability checks (never silently pass mismatched settings!)
    identity_keys = (
        "dataset_version",
        "dataset_manifest_sha256",
        "split",
        "config_name",
        "embedding_model",
        "embedding_revision",
        "reranker_model",
        "reranker_revision",
        "llm_model",
        "judge_model",
    )
    for key in identity_keys:
        bv, cv = b.get(key), c.get(key)
        if bv is not None and cv is not None and bv != cv:
            issues.append(
                RegressionIssue(
                    metric=key,
                    severity="incompatible",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"Incompatible {key}: baseline='{bv}' vs candidate='{cv}'.",
                )
            )

    b_qids, c_qids = b.get("question_ids"), c.get("question_ids")
    if b_qids is not None and c_qids is not None and sorted(b_qids) != sorted(c_qids):
        issues.append(
            RegressionIssue(
                metric="question_ids",
                severity="incompatible",
                baseline_value=len(b_qids),
                candidate_value=len(c_qids),
                message="Question subsets differ between baseline and candidate.",
            )
        )

    # Validate schema compatibility when mixing legacy vs modern artifacts unless explicit.
    b_sv, c_sv = b.get("schema_version"), c.get("schema_version")
    if b_sv != c_sv and "phase5-legacy" in (b_sv, c_sv):
        issues.append(
            RegressionIssue(
                metric="schema_version",
                severity="incompatible",
                baseline_value=b_sv,
                candidate_value=c_sv,
                message=f"Schema mismatch: baseline='{b_sv}' vs candidate='{c_sv}'. Legacy and modern artifacts are not directly comparable.",
            )
        )

    # Require complete identity metadata for modern (phase5.1-v1) artifacts.
    if b_sv == EVAL_SCHEMA_VERSION or c_sv == EVAL_SCHEMA_VERSION:
        for req_key in (
            "dataset_version",
            "dataset_manifest_sha256",
            "split",
            "question_ids",
            "config_name",
            "embedding_model",
            "embedding_revision",
            "llm_model",
            "judge_model",
        ):
            if not b.get(req_key) or not c.get(req_key):
                issues.append(
                    RegressionIssue(
                        metric=req_key,
                        severity="missing_metric",
                        baseline_value=b.get(req_key),
                        candidate_value=c.get(req_key),
                        message=f"Missing required identity field '{req_key}'.",
                    )
                )

    b_m = b["metrics"]
    c_m = c["metrics"]

    # 2. Mandatory lower-is-worse checks (with [0.0, 1.0] range validation)
    drop_specs: list[tuple[str, float, bool]] = [
        ("retrieval_evidence_recall", th.max_evidence_recall_drop, True),
        ("generation_context_full_hit", th.max_multi_evidence_coverage_drop, True),
        ("expected_fact_coverage", th.max_evidence_recall_drop, False),
        ("expected_fact_full_rate", th.max_multi_evidence_coverage_drop, False),
    ]
    for name, max_drop, required in drop_specs:
        bv, cv = b_m.get(name), c_m.get(name)
        if bv is None and cv is None and not required:
            continue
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
        if not (0.0 <= float(bv) <= 1.0) or not (0.0 <= float(cv) <= 1.0):
            issues.append(
                RegressionIssue(
                    metric=name,
                    severity="incompatible",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"Metric '{name}' out of valid normalized range [0.0, 1.0].",
                )
            )
            continue
        drop = float(bv) - float(cv)
        if drop > max_drop:
            issues.append(
                RegressionIssue(
                    metric=name,
                    severity="regression",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"'{name}' dropped by {drop:.4f} (allowed {max_drop:.4f}).",
                )
            )

    # 3. Mandatory higher-is-worse checks
    for name, max_inc in (
        ("incorrect_abstention_rate", th.max_incorrect_abstention_increase),
        ("citation_failure_rate", th.max_citation_failure_increase),
        ("budget_exhausted_rate", th.max_budget_exhaustion_increase),
    ):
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
        inc = float(cv) - float(bv)
        if inc > max_inc:
            issues.append(
                RegressionIssue(
                    metric=name,
                    severity="regression",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"'{name}' increased by {inc:.4f} (allowed {max_inc:.4f}).",
                )
            )

    # 4. Required RAGAS mean AND coverage checks
    b_ragas = b_m.get("ragas") or {}
    c_ragas = c_m.get("ragas") or {}
    ragas_limits = {
        "faithfulness": th.max_faithfulness_drop,
        "answer_relevancy": th.max_answer_relevancy_drop,
        "context_precision": th.max_context_precision_drop,
        "context_recall": th.max_context_recall_drop,
    }
    for m_name in required_ragas_metrics:
        b_entry = b_ragas.get(m_name) or {}
        c_entry = c_ragas.get(m_name) or {}
        bv, cv = b_entry.get("mean"), c_entry.get("mean")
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
        if not (0.0 <= float(bv) <= 1.0) or not (0.0 <= float(cv) <= 1.0):
            issues.append(
                RegressionIssue(
                    metric=f"ragas.{m_name}",
                    severity="incompatible",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"RAGAS '{m_name}' score out of valid range [0.0, 1.0].",
                )
            )
            continue
        allowed = ragas_limits.get(m_name, 0.08)
        drop = float(bv) - float(cv)
        if drop > allowed:
            issues.append(
                RegressionIssue(
                    metric=f"ragas.{m_name}",
                    severity="regression",
                    baseline_value=bv,
                    candidate_value=cv,
                    message=f"RAGAS '{m_name}' dropped by {drop:.4f} (allowed {allowed:.4f}).",
                )
            )

        # Require coverage & internal denominator consistency on modern schema artifacts.
        b_cov, c_cov = b_entry.get("coverage_rate"), c_entry.get("coverage_rate")
        if (b_sv == EVAL_SCHEMA_VERSION or c_sv == EVAL_SCHEMA_VERSION) and (
            not _is_valid_num(b_cov) or not _is_valid_num(c_cov)
        ):
            issues.append(
                RegressionIssue(
                    metric=f"ragas.{m_name}.coverage_rate",
                    severity="missing_metric",
                    baseline_value=b_cov,
                    candidate_value=c_cov,
                    message=f"Missing required coverage_rate for RAGAS metric '{m_name}'.",
                )
            )
        elif _is_valid_num(b_cov) and _is_valid_num(c_cov):
            cov_drop = float(b_cov) - float(c_cov)
            if cov_drop > th.max_ragas_coverage_drop:
                issues.append(
                    RegressionIssue(
                        metric=f"ragas.{m_name}.coverage_rate",
                        severity="regression",
                        baseline_value=b_cov,
                        candidate_value=c_cov,
                        message=(
                            f"RAGAS '{m_name}' coverage dropped by {cov_drop:.4f} "
                            f"(allowed {th.max_ragas_coverage_drop:.4f})."
                        ),
                    )
                )
        for tag, entry in (("baseline", b_entry), ("candidate", c_entry)):
            tot = entry.get("total_samples")
            app = entry.get("applicable_count")
            inapp = entry.get("inapplicable_count")
            ev = entry.get("evaluated_count")
            err = entry.get("execution_failure_count")
            if all(isinstance(x, int) and not isinstance(x, bool) for x in (tot, app, inapp, ev, err)):
                if app + inapp != tot or ev + err != app:
                    issues.append(
                        RegressionIssue(
                            metric=f"ragas.{m_name}.denominators",
                            severity="incompatible",
                            baseline_value=None,
                            candidate_value=None,
                            message=(
                                f"Inconsistent {tag} denominators for '{m_name}': "
                                f"total={tot}, app={app}, inapp={inapp}, eval={ev}, err={err}."
                            ),
                        )
                    )

    # 5. Latency comparison (enforced only on matching hardware; informational otherwise).
    b_lat, c_lat = b_m.get("mean_latency_ms"), c_m.get("mean_latency_ms")
    same_hw = bool(b.get("hardware")) and b.get("hardware") == c.get("hardware")
    if _is_valid_num(b_lat) and _is_valid_num(c_lat) and float(b_lat) > 0:
        ratio = float(c_lat) / float(b_lat)
        if ratio > th.max_latency_ratio:
            issues.append(
                RegressionIssue(
                    metric="mean_latency_ms",
                    severity="regression" if same_hw else "info",
                    baseline_value=b_lat,
                    candidate_value=c_lat,
                    message=(
                        f"Mean latency is {ratio:.2f}x baseline "
                        f"({'comparable hardware' if same_hw else 'informational: hardware differs/unknown'})."
                    ),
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
    parser.add_argument("--config", default=None, help="Explicit configuration name when artifact has multiple configs.")
    parser.add_argument("--require-ragas", nargs="*", default=[])
    parser.add_argument("--report-out", type=Path, default=None, help="Optional JSON regression report output path.")
    args = parser.parse_args()

    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    except Exception as err:
        print(f"Regression gate: FAIL (exit=2)\n  [INCOMPATIBLE] json_load: {err}")
        sys.exit(2)

    passed, issues, code = check_regression(
        baseline,
        candidate,
        config_name=args.config,
        required_ragas_metrics=tuple(args.require_ragas),
    )
    print(f"Regression gate: {'PASS' if passed else 'FAIL'} (exit={code})")
    for i in issues:
        print(f"  [{i.severity.upper()}] {i.metric}: {i.message}")

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(
            json.dumps(
                {
                    "passed": passed,
                    "exit_code": code,
                    "config": args.config,
                    "issues": [asdict(i) for i in issues],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    sys.exit(code)


if __name__ == "__main__":
    main()
