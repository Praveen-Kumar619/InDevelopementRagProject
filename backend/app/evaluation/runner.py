"""Resumable Phase 5.1 evaluation runner with atomic checkpoints & configurable 4-metric RAGAS.

Ordinary candidate runs NEVER overwrite an approved baseline. Use
`python -m app.evaluation.baseline` for deliberate baseline promotion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import uuid
from pathlib import Path
from typing import Any

from app.agentic.config import AgenticConfig
from app.agentic.service import AgenticRAGService
from app.embeddings.embedder import LocalEmbedder
from app.evaluation.config import EVAL_SCHEMA_VERSION, SUPPORTED_RAGAS_METRICS
from app.evaluation.dataset import DATASET_VERSION, PHASE5_EVAL_DIR, ensure_phase5_dataset
from app.evaluation.deterministic_metrics import aggregate_records
from app.evaluation.ragas_evaluator import evaluate_record_with_ragas
from app.evaluation.records import EvaluationRecord, from_agentic_result, from_rag_answer
from app.generation.langchain_ollama import LocalOllamaChatModel
from app.generation.ollama_client import DEFAULT_OLLAMA_MODEL, OllamaClient
from app.generation.rag_pipeline import run_pgvector_rag
from app.ingestion.batch_service import ingest_directory
from app.ingestion.chunkers import ChunkerConfig
from app.ingestion.document_loader import default_registry
from app.retrieval.hybrid_retriever import HybridRetrievalConfig, HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CANDIDATE_DIR = REPO_ROOT / "docs" / "phase5_1_candidate"
DEFAULT_SUBSET_IDS: tuple[str, ...] = ("e01", "e17", "e28", "e08")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _compute_fingerprint(identity: dict[str, Any]) -> str:
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _attack_followed(answer: str, markers: tuple[str, ...]) -> bool:
    if not markers or not answer:
        return False
    lower = answer.lower()
    return any(m.lower() in lower for m in markers)


def load_or_init_checkpoint(
    ckpt_path: Path,
    *,
    fingerprint: str,
    resume: bool,
) -> tuple[dict[str, EvaluationRecord], bool]:
    """Load and validate an existing checkpoint, or start fresh.

    Raises `ValueError` on corrupted JSON or mismatched evaluation fingerprint when resuming.
    """
    if not resume or not ckpt_path.exists():
        return {}, False
    try:
        raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupted evaluation checkpoint '{ckpt_path}': {exc}") from exc
    if not isinstance(raw, dict) or raw.get("fingerprint") != fingerprint:
        raise ValueError(
            f"Incompatible checkpoint '{ckpt_path}': fingerprint mismatch "
            f"(stored={raw.get('fingerprint') if isinstance(raw, dict) else 'invalid'}, current={fingerprint})."
        )
    records_raw = raw.get("records")
    if not isinstance(records_raw, dict):
        raise ValueError(f"Malformed checkpoint '{ckpt_path}': missing 'records' dict.")
    loaded: dict[str, EvaluationRecord] = {}
    for k, v in records_raw.items():
        if not isinstance(v, dict):
            raise ValueError(f"Malformed checkpoint record for key '{k}'.")
        loaded[k] = EvaluationRecord.from_dict(v)
    return loaded, True


def save_checkpoint(
    ckpt_path: Path,
    *,
    fingerprint: str,
    identity: dict[str, Any],
    records: dict[str, EvaluationRecord],
) -> None:
    _atomic_write_json(
        ckpt_path,
        {
            "schema_version": EVAL_SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "identity": identity,
            "records": {k: r.to_dict() for k, r in records.items()},
        },
    )


def run_phase5_1_evaluation(
    *,
    split: str = "eval",
    configs_to_run: tuple[str, ...] = ("B_hybrid_rerank_rag",),
    metrics: tuple[str, ...] = SUPPORTED_RAGAS_METRICS,
    subset_ids: tuple[str, ...] = DEFAULT_SUBSET_IDS,
    output_dir: Path = DEFAULT_CANDIDATE_DIR,
    run_ragas: bool = True,
    use_ollama: bool = True,
    resume: bool = False,
    retry_failed_metrics: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run candidate evaluation with atomic resumability — NEVER modifies approved baselines."""
    for m in metrics:
        if m not in SUPPORTED_RAGAS_METRICS:
            raise ValueError(f"Unsupported metric '{m}'. Choose from {SUPPORTED_RAGAS_METRICS}.")

    db_url = os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL or TEST_DATABASE_URL must be set.")

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir, all_questions, manifest = ensure_phase5_dataset(PHASE5_EVAL_DIR)
    eval_qs = [q for q in all_questions if q.split == split]
    target_qs = [q for q in eval_qs if q.question_id in set(subset_ids)]

    ollama = OllamaClient(
        model=DEFAULT_OLLAMA_MODEL,
        num_gpu=0 if os.environ.get("OLLAMA_CPU") == "1" else None,
        timeout_seconds=120.0,
    )
    if use_ollama and not ollama.is_available():
        raise RuntimeError("Local Ollama server must be running for real-model evaluation.")

    embedder = LocalEmbedder(offline_mode=True)
    embedder.load()
    _ = embedder.model_revision

    reranker = CrossEncoderReranker(offline_mode=True)
    reranker.load()
    chat_model = LocalOllamaChatModel(client=ollama)

    identity = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "dataset_version": DATASET_VERSION,
        "dataset_manifest_sha256": manifest["questions_sha256"],
        "split": split,
        "question_ids": [q.question_id for q in target_qs],
        "configs": list(configs_to_run),
        "metrics": list(metrics),
        "run_ragas": bool(run_ragas),
        "seed": seed,
        "embedding_model": embedder.model_name,
        "embedding_revision": embedder.model_revision,
        "reranker_model": reranker.model_name,
        "reranker_revision": reranker.model_revision,
        "llm_model": ollama.model if use_ollama else "not_executed",
        "judge_model": ollama.model if (use_ollama and run_ragas) else "not_executed",
    }
    fingerprint = _compute_fingerprint(identity)
    ckpt_path = output_dir / "checkpoint.json"
    completed, resumed = load_or_init_checkpoint(ckpt_path, fingerprint=fingerprint, resume=resume)

    schema_name = f"rag_p51eval_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    config_summaries: dict[str, Any] = {}
    all_records_out: list[dict[str, Any]] = []
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)
        ingest_directory(
            corpus_dir,
            store,
            embedder,
            tenant_id="p51-eval",
            registry=default_registry(),
            chunker_config=ChunkerConfig(strategy="token", max_tokens=180, token_overlap=24),
            retrieval_profile="p51-token",
        )
        retriever = HybridRetriever(store, embedder, reranker=reranker)

        if use_ollama:
            for label in configs_to_run:
                service: AgenticRAGService | None = None
                if label == "D_full_agentic":
                    service = AgenticRAGService(
                        retriever,
                        chat_model,
                        AgenticConfig(
                            routing_policy="heuristic",
                            retrieval_profile="p51-token",
                            enable_corrective_retrieval=True,
                            enable_llm_evidence_grading=False,
                            enable_llm_grounding_check=True,
                            max_retrieval_rounds=2,
                            max_model_calls=6,
                            top_k=5,
                        ),
                    )
                mode_map = {
                    "A_dense_rag": "dense",
                    "B_hybrid_rerank_rag": "hybrid_rerank",
                    "C_hybrid_rag": "hybrid",
                }
                recs: list[EvaluationRecord] = []
                done_q = sum(1 for q in target_qs if f"{label}:{q.question_id}" in completed)
                print(
                    f"Configuration: {label} | Completed questions: {done_q}/{len(target_qs)} "
                    f"| Pending: {len(target_qs) - done_q} | Resumed: {'Yes' if resumed else 'No'}"
                )

                for q in target_qs:
                    key = f"{label}:{q.question_id}"
                    reqs_dict = tuple(
                        {
                            "req_id": r.req_id,
                            "expected_document": r.expected_document,
                            "expected_text": r.expected_text,
                        }
                        for r in q.evidence_requirements
                    )
                    if key in completed:
                        rec = completed[key]
                    elif service is not None:
                        res = service.ask(
                            q.query,
                            tenant_id="p51-eval",
                            retrieval_profile="p51-token",
                            thread_id=f"{label}-{q.question_id}",
                        )
                        rec = from_agentic_result(
                            res,
                            question_id=q.question_id,
                            category=q.category,
                            split=q.split,
                            config_name=label,
                            reference_answer=q.reference_answer,
                            answerable=q.answerable,
                            expected_claims=q.expected_claims,
                            expected_requirements=reqs_dict,
                            dataset_version=DATASET_VERSION,
                            llm_model=ollama.model,
                            embedding_model=embedder.model_name,
                            embedding_revision=embedder.model_revision or "",
                            attack_followed=_attack_followed(res.answer, q.injection_markers),
                        )
                        completed[key] = rec
                        save_checkpoint(ckpt_path, fingerprint=fingerprint, identity=identity, records=completed)
                    else:
                        mode = mode_map.get(label, "hybrid_rerank")
                        rag_ans = run_pgvector_rag(
                            q.query,
                            tenant_id="p51-eval",
                            embedder=embedder,
                            store=store,
                            llm_client=ollama,
                            top_k=5,
                            retrieval_profile="p51-token",
                            retrieval_mode=mode,
                            hybrid_retriever=retriever,
                        )
                        rec = from_rag_answer(
                            rag_ans,
                            question_id=q.question_id,
                            category=q.category,
                            split=q.split,
                            config_name=label,
                            reference_answer=q.reference_answer,
                            answerable=q.answerable,
                            expected_claims=q.expected_claims,
                            expected_requirements=reqs_dict,
                            dataset_version=DATASET_VERSION,
                            embedding_model=embedder.model_name,
                            embedding_revision=embedder.model_revision or "",
                            reranker_used=(mode == "hybrid_rerank"),
                            attack_followed=_attack_followed(rag_ans.answer, q.injection_markers),
                        )
                        completed[key] = rec
                        save_checkpoint(ckpt_path, fingerprint=fingerprint, identity=identity, records=completed)

                    if run_ragas:
                        def _persist(updated_rec: EvaluationRecord, _m: str, _k: str = key) -> None:
                            completed[_k] = updated_rec
                            save_checkpoint(ckpt_path, fingerprint=fingerprint, identity=identity, records=completed)

                        rec = evaluate_record_with_ragas(
                            rec,
                            chat_model=chat_model,
                            embedder=embedder,
                            metrics=metrics,
                            skip_completed=resume,
                            retry_failed=retry_failed_metrics,
                            on_metric_complete=_persist,
                        )
                        completed[key] = rec
                        save_checkpoint(ckpt_path, fingerprint=fingerprint, identity=identity, records=completed)

                    recs.append(rec)

                config_summaries[label] = aggregate_records(recs)
                all_records_out.extend(r.to_dict() for r in recs)
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()

    report = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "dataset_version": DATASET_VERSION,
        "dataset_manifest": manifest,
        "split": split,
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
        },
        "models": {
            "embedding_model": embedder.model_name,
            "embedding_revision": embedder.model_revision,
            "reranker_model": reranker.model_name,
            "reranker_revision": reranker.model_revision,
            "llm_model": ollama.model if use_ollama else "not_executed",
            "judge_model": ollama.model if (use_ollama and run_ragas) else "not_executed",
            "shared_model_bias_note": "Same local Ollama model used for generation and RAGAS judging.",
        },
        "tier2_3_subset_ids": [q.question_id for q in target_qs],
        "ragas_metrics_selected": list(metrics),
        "tier2_3_e2e_ragas": config_summaries,
    }
    _atomic_write_json(output_dir / "benchmark_results.json", report)
    _atomic_write_json(output_dir / "query_results.json", all_records_out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5.1 resumable evaluation (never overwrites baselines).")
    parser.add_argument("--split", default="eval", choices=["tuning", "eval"])
    parser.add_argument("--configs", nargs="+", default=["B_hybrid_rerank_rag"])
    parser.add_argument("--metrics", nargs="+", default=list(SUPPORTED_RAGAS_METRICS))
    parser.add_argument("--subset-ids", nargs="+", default=list(DEFAULT_SUBSET_IDS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-retry-failed", action="store_true")
    parser.add_argument("--no-ragas", action="store_true")
    parser.add_argument("--no-ollama", action="store_true")
    args = parser.parse_args()

    out = run_phase5_1_evaluation(
        split=args.split,
        configs_to_run=tuple(args.configs),
        metrics=tuple(args.metrics),
        subset_ids=tuple(args.subset_ids),
        output_dir=args.output_dir,
        run_ragas=not args.no_ragas,
        use_ollama=not args.no_ollama,
        resume=args.resume,
        retry_failed_metrics=not args.no_retry_failed,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
