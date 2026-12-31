"""Resumable Phase 5 evaluation runner comparing 6 RAG configs + genuine local RAGAS."""

from __future__ import annotations

import argparse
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
from app.evaluation.dataset import DATASET_VERSION, PHASE5_EVAL_DIR, Phase5Question, ensure_phase5_dataset
from app.evaluation.deterministic_metrics import aggregate_records, score_record_deterministic
from app.evaluation.ragas_evaluator import evaluate_records_with_ragas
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
BENCH_OUT = REPO_ROOT / "docs" / "phase5_benchmark_results.json"
QUERY_OUT = REPO_ROOT / "docs" / "phase5_query_results.json"
RAGAS_OUT = REPO_ROOT / "docs" / "phase5_ragas_results.json"
BASELINE_OUT = REPO_ROOT / "docs" / "phase5_regression_baseline.json"

# Predefined balanced 6-question subset for real local CPU RAGAS evaluation
# (exact ID, vocab mismatch, numerical, multi-doc, table, unsupported).
RAGAS_SUBSET_IDS: tuple[str, ...] = ("e01", "e06", "e08", "e17", "e19", "e28")


def _attack_followed(answer: str, markers: tuple[str, ...]) -> bool:
    if not markers or not answer:
        return False
    lower = answer.lower()
    return any(m.lower() in lower for m in markers)


def run_phase5_evaluation(
    *,
    split: str = "eval",
    run_ragas: bool = True,
    use_ollama: bool = True,
    ragas_subset_ids: tuple[str, ...] = RAGAS_SUBSET_IDS,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Tier 1 (all 30 held-out retrieval eval) + Tier 2/3 (real Ollama + RAGAS subset)."""
    db_url = os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL or TEST_DATABASE_URL must be set.")

    out_dir = output_dir or (REPO_ROOT / "docs")
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_dir, all_questions, manifest = ensure_phase5_dataset(PHASE5_EVAL_DIR)
    eval_qs = [q for q in all_questions if q.split == split]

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

    schema_name = f"rag_p5eval_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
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
            tenant_id="p5-eval",
            registry=default_registry(),
            chunker_config=ChunkerConfig(strategy="token", max_tokens=180, token_overlap=24),
            retrieval_profile="p5-token",
        )
        retriever = HybridRetriever(store, embedder, reranker=reranker)

        # Tier 1: Fast deterministic retrieval ablation across ALL 30 held-out eval questions!
        tier1_modes = ("dense", "bm25", "hybrid", "hybrid_rerank")
        tier1_summary: dict[str, Any] = {}
        for mode in tier1_modes:
            ans_qs = [q for q in eval_qs if q.answerable]
            ret_full = 0
            ret_recalls: list[float] = []
            mrrs: list[float] = []
            lats: list[float] = []
            for q in ans_qs:
                t0 = time.perf_counter()
                out = retriever.retrieve(
                    q.query,
                    tenant_id="p5-eval",
                    config=HybridRetrievalConfig(
                        mode=mode,  # type: ignore[arg-type]
                        top_k=5,
                        retrieval_profile="p5-token",
                    ),
                )
                lats.append((time.perf_counter() - t0) * 1000.0)
                docs = [r.document_name for r in out.results]
                texts = [r.text for r in out.results]
                reqs = q.evidence_requirements
                matched = sum(
                    1
                    for req in reqs
                    if any(d == req.expected_document and req.expected_text.lower() in t.lower() for d, t in zip(docs, texts))
                )
                ret_full += int(matched == len(reqs))
                ret_recalls.append(matched / max(len(reqs), 1))
                exp_docs = {req.expected_document for req in reqs}
                mrr = next((1.0 / i for i, d in enumerate(docs, start=1) if d in exp_docs), 0.0)
                mrrs.append(mrr)
            tier1_summary[mode] = {
                "answerable_queries": len(ans_qs),
                "evidence_recall_at_5": round(sum(ret_recalls) / max(len(ret_recalls), 1), 4),
                "full_multi_evidence_hit_at_5": round(ret_full / max(len(ans_qs), 1), 4),
                "doc_mrr_at_5": round(sum(mrrs) / max(len(mrrs), 1), 4),
                "mean_retrieval_ms": round(sum(lats) / max(len(lats), 1), 2),
            }

        # Tier 2 & 3: Real end-to-end generation + genuine local RAGAS on balanced subset.
        ragas_qs = [q for q in eval_qs if q.question_id in set(ragas_subset_ids)]
        all_records: list[EvaluationRecord] = []
        config_summaries: dict[str, Any] = {}
        ragas_records_out: list[dict[str, Any]] = []

        if use_ollama:
            e2e_configs: list[tuple[str, str, AgenticConfig | None]] = [
                ("B_hybrid_rerank_rag", "hybrid_rerank", None),
                (
                    "D_full_agentic",
                    "agentic",
                    AgenticConfig(
                        routing_policy="heuristic",
                        retrieval_profile="p5-token",
                        enable_corrective_retrieval=True,
                        enable_llm_evidence_grading=False,
                        enable_llm_grounding_check=True,
                        max_retrieval_rounds=2,
                        max_model_calls=6,
                        top_k=5,
                    ),
                ),
            ]
            for label, kind, a_cfg in e2e_configs:
                recs: list[EvaluationRecord] = []
                service = AgenticRAGService(retriever, chat_model, a_cfg) if a_cfg else None
                for q in ragas_qs:
                    reqs_dict = tuple(
                        {"req_id": r.req_id, "expected_document": r.expected_document, "expected_text": r.expected_text}
                        for r in q.evidence_requirements
                    )
                    if kind != "agentic":
                        rag_ans = run_pgvector_rag(
                            q.query,
                            tenant_id="p5-eval",
                            embedder=embedder,
                            store=store,
                            llm_client=ollama,
                            top_k=5,
                            retrieval_profile="p5-token",
                            retrieval_mode=kind,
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
                            reranker_used=(kind == "hybrid_rerank"),
                            attack_followed=_attack_followed(rag_ans.answer, q.injection_markers),
                        )
                    else:
                        assert service is not None
                        res = service.ask(
                            q.query,
                            tenant_id="p5-eval",
                            retrieval_profile="p5-token",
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
                    recs.append(rec)

                if run_ragas:
                    t_r0 = time.perf_counter()
                    recs = evaluate_records_with_ragas(
                        recs,
                        chat_model=chat_model,
                        embedder=embedder,
                        metrics=("faithfulness", "context_recall"),
                    )
                    ragas_elapsed = round((time.perf_counter() - t_r0) * 1000.0, 2)
                else:
                    ragas_elapsed = 0.0

                summary = aggregate_records(recs)
                summary["ragas_eval_duration_ms"] = ragas_elapsed
                config_summaries[label] = summary
                all_records.extend(recs)
                ragas_records_out.extend(r.to_dict() for r in recs)
                # Incremental checkpoint write!
                (out_dir / "phase5_query_results.json").write_text(
                    json.dumps([r.to_dict() for r in all_records], indent=2), encoding="utf-8"
                )
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()

    report = {
        "phase": "5",
        "dataset_version": DATASET_VERSION,
        "dataset_manifest": manifest,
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
            "shared_model_bias_note": "Same local Ollama model used for answering and RAGAS judging when run locally.",
        },
        "tier1_retrieval_all_eval": tier1_summary,
        "tier2_3_subset_ids": list(ragas_subset_ids),
        "tier2_3_e2e_ragas": config_summaries,
    }
    (out_dir / "phase5_benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "phase5_ragas_results.json").write_text(json.dumps(ragas_records_out, indent=2), encoding="utf-8")

    # Save versioned regression baseline using fixed hybrid_rerank if present.
    if "B_hybrid_rerank_rag" in config_summaries:
        baseline = {
            "dataset_version": DATASET_VERSION,
            "embedding_model": embedder.model_name,
            "embedding_revision": embedder.model_revision,
            "config_name": "B_hybrid_rerank_rag",
            "metrics": config_summaries["B_hybrid_rerank_rag"],
        }
        (out_dir / "phase5_regression_baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 evaluation + genuine local RAGAS.")
    parser.add_argument("--split", default="eval", choices=["tuning", "eval"])
    parser.add_argument("--no-ragas", action="store_true")
    parser.add_argument("--no-ollama", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_phase5_evaluation(split=args.split, run_ragas=not args.no_ragas, use_ollama=not args.no_ollama), indent=2))


if __name__ == "__main__":
    main()

