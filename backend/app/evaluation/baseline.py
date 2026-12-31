"""Explicit baseline promotion CLI (Phase 5.1 M2).

Ordinary evaluation runs NEVER overwrite an approved baseline. Promotion requires
deliberate invocation of this module.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.evaluation.config import EVAL_SCHEMA_VERSION
from app.evaluation.regression import normalize_artifact


def promote_baseline(
    candidate_path: Path,
    approve_to: Path,
    *,
    config_name: str,
    note: str = "",
) -> dict[str, Any]:
    """Validate and atomically promote a candidate configuration into an approved baseline."""
    raw = json.loads(candidate_path.read_text(encoding="utf-8"))
    normalized = normalize_artifact(raw, config_name=config_name)
    if not normalized.get("dataset_version") or not normalized.get("config_name"):
        raise ValueError("Candidate artifact is missing required identity metadata.")

    baseline_doc = {
        **normalized,
        "schema_version": EVAL_SCHEMA_VERSION,
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "promoted_from": str(candidate_path),
        "approval_note": note,
    }
    approve_to.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = approve_to.with_suffix(approve_to.suffix + ".tmp")
    tmp_path.write_text(json.dumps(baseline_doc, indent=2), encoding="utf-8")
    os.replace(tmp_path, approve_to)
    return baseline_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Explicitly promote a candidate artifact to an approved baseline.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--approve-to", type=Path, required=True)
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    promote_baseline(args.candidate, args.approve_to, config_name=args.config, note=args.note)
    print(f"Promoted config '{args.config}' to approved baseline: {args.approve_to}")


if __name__ == "__main__":
    main()

