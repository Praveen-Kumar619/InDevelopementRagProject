"""Phase 3 retrieval ablation benchmark (Dense, BM25, Hybrid RRF, Hybrid + Cross-Encoder) & scalability."""

from __future__ import annotations

import json
import os
import platform
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from app.embeddings.embedder import LocalEmbedder
from app.ingestion.batch_service import ingest_directory
from app.ingestion.benchmark import (
    DEFAULT_EVAL_DIR as PHASE21_EVAL_DIR,
    EvalQuestion,
    ensure_eval_dataset as ensure_phase21_dataset,
    is_evidence_hit,
    score_retrieval_results,
    validate_eval_dataset,
)
from app.ingestion.chunkers import ChunkerConfig
from app.ingestion.document_loader import default_registry
from app.retrieval.bm25_search import BM25ChunkRecord, BM25Index, BM25IndexManager
from app.retrieval.hybrid_retriever import HybridRetrievalConfig, HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_search import SearchResult
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector

REPO_ROOT = Path(__file__).resolve().parents[3]
CHALLENGE_DIR = REPO_ROOT / "data" / "eval_phase3_challenge"
DEFAULT_RESULTS_PATH = REPO_ROOT / "docs" / "phase3_benchmark_results.json"


def ensure_challenge_dataset(
    challenge_dir: Path = CHALLENGE_DIR,
) -> tuple[Path, list[EvalQuestion], dict[str, list[str]]]:
    """Create a reproducible Phase 3 challenge corpus with hard negatives, identifiers, and multi-chunk facts."""
    corpus_dir = challenge_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact technical identifiers & near-duplicate/hard-negative documents
    (corpus_dir / "01_error_codes_prod.txt").write_text(
        "Production Error Code Runbook (Active 2026)\n"
        "Code ERR-PGV-409 indicates a chunk ID collision during atomic vector ingestion.\n"
        "Code ERR-OLL-504 indicates local Ollama inference timed out after 120 seconds.\n"
        "Code ERR-TEN-403 indicates a cross-tenant isolation violation at the generation boundary.\n",
        encoding="utf-8",
    )
    (corpus_dir / "02_error_codes_deprecated.txt").write_text(
        "Legacy Error Code Draft (Deprecated 2023)\n"
        "Code ERR-PGV-408 previously indicated a transient socket retry.\n"
        "Code ERR-OLL-502 previously indicated an unconfigured proxy.\n"
        "Note: Do not use deprecated 2023 codes for production incident triage.\n",
        encoding="utf-8",
    )
    (corpus_dir / "03_tls_cipher_standard.txt").write_text(
        "Cryptographic Transport Standard\n"
        "All internal service-to-service traffic must enforce TLS-1.3-STRICT per RFC-8446.\n"
        "Hardware authentication keys must comply with FIDO2-HW-KEY level 2.\n",
        encoding="utf-8",
    )
    (corpus_dir / "04_sla_tiers_active.txt").write_text(
        "Enterprise SLA Tiers (Production)\n"
        "Tier SLA-P0-99.95 guarantees 99.95% monthly uptime and 15-minute response.\n"
        "Tier SLA-P1-99.90 guarantees 99.90% monthly uptime and 30-minute response.\n",
        encoding="utf-8",
    )
    (corpus_dir / "05_sla_tiers_sandbox.txt").write_text(
        "Sandbox Environment SLA (Non-Production)\n"
        "Sandbox environments have no uptime SLA and reset every Sunday at 02:00 UTC.\n",
        encoding="utf-8",
    )
    (corpus_dir / "06_multi_part_dr_plan_a.txt").write_text(
        "Disaster Recovery Plan — Part A: Database Recovery\n"
        "Primary PostgreSQL WAL archives replicate every 60 seconds to local NVMe snapshots (RPO-60S).\n",
        encoding="utf-8",
    )
    (corpus_dir / "07_multi_part_dr_plan_b.txt").write_text(
        "Disaster Recovery Plan — Part B: Failover Verification\n"
        "Failover drills must complete full service restoration within 20 minutes (RTO-20M).\n",
        encoding="utf-8",
    )
    (corpus_dir / "08_semantic_paraphrase_benefits.txt").write_text(
        "Employee Wellness & Commuter Support\n"
        "Staff members are eligible for a monthly public transit reimbursement of 85 EUR.\n"
        "Annual dental and vision coverage is included up to 600 EUR per calendar year.\n",
        encoding="utf-8",
    )

    questions = [
        EvalQuestion("c01", "eval", "What does error code ERR-PGV-409 mean?", "01_error_codes_prod.txt", "chunk ID collision", True),
        EvalQuestion("c02", "eval", "Which RFC governs TLS-1.3-STRICT?", "03_tls_cipher_standard.txt", "RFC-8446", True),
        EvalQuestion("c03", "eval", "What uptime does SLA-P0-99.95 guarantee?", "04_sla_tiers_active.txt", "99.95% monthly uptime", True),
        EvalQuestion("c04", "eval", "What is the error code for a cross-tenant isolation violation?", "01_error_codes_prod.txt", "ERR-TEN-403", True),
        EvalQuestion("c05", "eval", "How much can employees claim each month for train or bus commuting?", "08_semantic_paraphrase_benefits.txt", "85 EUR", True),
        EvalQuestion("c06", "eval", "What is the RPO target for PostgreSQL WAL replication?", "06_multi_part_dr_plan_a.txt", "RPO-60S", True),
        EvalQuestion("c07", "eval", "What is the RTO target for disaster recovery failover?", "07_multi_part_dr_plan_b.txt", "RTO-20M", True),
        EvalQuestion("c08", "eval", "What is the company's quantum encryption key policy?", None, None, False),
    ]
    # Multi-evidence mapping for c06/c07 combined DR question
    multi_evidence = {
        "c06": ["06_multi_part_dr_plan_a.txt"],
        "c07": ["07_multi_part_dr_plan_b.txt"],
    }

    (challenge_dir / "questions.json").write_text(
        json.dumps([asdict(q) for q in questions], indent=2),
        encoding="utf-8",
    )
    return corpus_dir, questions, multi_evidence


def _run_ablation_on_corpus(
    *,
    corpus_dir: Path,
    questions: list[EvalQuestion],
    store: PgVectorStore,
    embedder: LocalEmbedder,
    reranker: CrossEncoderReranker,
    tenant_id: str,
    profile: str,
) -> list[dict[str, Any]]:
    registry = default_registry()
    chunk_cfg = ChunkerConfig(strategy="token", max_tokens=180, token_overlap=24)

    # Validate ground truth on loaded docs before benchmarking.
    loaded_docs = [registry.load(p, tenant_id=tenant_id) for p in sorted(corpus_dir.iterdir()) if p.is_file()]
    validate_eval_dataset(loaded_docs, questions)

    ingest_directory(
        corpus_dir,
        store,
        embedder,
        tenant_id=tenant_id,
        registry=registry,
        chunker_config=chunk_cfg,
        retrieval_profile=profile,
    )

    answerable = [q for q in questions if q.answerable]
    unsupported = [q for q in questions if not q.answerable]
    bm25_mgr = BM25IndexManager()
    # Warm BM25 index once before timing queries
    bm25_mgr.get_or_build(store, tenant_id=tenant_id, retrieval_profile=profile)

    retriever = HybridRetriever(store, embedder, bm25_manager=bm25_mgr, reranker=reranker)
    modes = ("dense", "bm25", "hybrid", "hybrid_rerank")
    summary: list[dict[str, Any]] = []

    for mode in modes:
        results_by_qid: dict[str, list[SearchResult]] = {}
        latencies_ms: list[float] = []
        rerank_latencies_ms: list[float] = []
        fallback_count = 0

        for q in answerable:
            cfg = HybridRetrievalConfig(
                mode=mode,  # type: ignore[arg-type]
                top_k=5,
                bm25_k=20,
                dense_k=20,
                fused_k=20,
                rrf_k=60,
                retrieval_profile=profile,
            )
            out = retriever.retrieve(q.query, tenant_id=tenant_id, config=cfg)
            results_by_qid[q.question_id] = list(out.results)
            latencies_ms.append(out.diagnostics.total_ms)
            if mode == "hybrid_rerank":
                rerank_latencies_ms.append(out.diagnostics.rerank_ms)
            if out.diagnostics.fallback_used:
                fallback_count += 1

        # Also record unsupported query behavior separately (never mixed into answerable recall)
        unsup_top_scores: list[float] = []
        for q in unsupported:
            cfg = HybridRetrievalConfig(
                mode=mode,  # type: ignore[arg-type]
                top_k=5,
                retrieval_profile=profile,
            )
            out = retriever.retrieve(q.query, tenant_id=tenant_id, config=cfg)
            if out.results:
                unsup_top_scores.append(round(out.results[0].score, 4))

        metrics = score_retrieval_results(answerable, results_by_qid)
        arr = np.asarray(latencies_ms, dtype=np.float64)
        row: dict[str, Any] = {
            "mode": mode,
            "answerable_queries": len(answerable),
            "unsupported_queries": len(unsupported),
            **metrics,
            "mean_latency_ms": round(float(np.mean(arr)), 2),
            "median_latency_ms": round(float(np.median(arr)), 2),
            "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
            "fallback_count": fallback_count,
            "unsupported_top1_scores": unsup_top_scores,
        }
        if rerank_latencies_ms:
            row["mean_rerank_ms"] = round(float(np.mean(rerank_latencies_ms)), 2)
        summary.append(row)
    return summary


def run_bm25_scalability_experiment() -> list[dict[str, Any]]:
    """Measure BM25 index build, refresh, and query latency across synthetic chunk counts."""
    results: list[dict[str, Any]] = []
    vocab = [
        "annual", "leave", "sick", "fido2", "ssh", "pgvector", "postgres", "ollama",
        "sev-1", "incident", "finance", "expense", "receipt", "soc2", "vendor", "backup",
    ]
    for n_chunks in (100, 500, 1000, 2000):
        chunks = [
            BM25ChunkRecord(
                chunk_id=f"syn:v1:p{i}:c1",
                document_id=f"doc-{i // 5}",
                document_name=f"doc_{i // 5}.txt",
                document_version=1,
                tenant_id="scale-t",
                page_number=1,
                physical_page_number=None,
                text=f"Policy section {i} covers {vocab[i % len(vocab)]} and {vocab[(i * 3) % len(vocab)]} compliance SLA-{i}.",
                retrieval_profile="scale",
            )
            for i in range(1, n_chunks + 1)
        ]
        t0 = time.perf_counter()
        idx = BM25Index(chunks, tenant_id="scale-t", retrieval_profile="scale")
        build_ms = (time.perf_counter() - t0) * 1000.0

        q_latencies: list[float] = []
        for q in ("fido2 ssh compliance", "annual leave policy", "SLA-42 backup"):
            tq = time.perf_counter()
            idx.search(q, top_k=10)
            q_latencies.append((time.perf_counter() - tq) * 1000.0)

        # Approximate in-memory token footprint (pointers + strings)
        approx_kb = sum(len(c.text.encode("utf-8")) for c in chunks) / 1024.0
        results.append(
            {
                "chunks": n_chunks,
                "build_ms": round(build_ms, 2),
                "mean_query_ms": round(float(np.mean(q_latencies)), 3),
                "approx_corpus_text_kb": round(approx_kb, 2),
            }
        )
    return results


def run_phase3_benchmark(output_path: Path = DEFAULT_RESULTS_PATH) -> dict[str, Any]:
    db_url = os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL or TEST_DATABASE_URL must be set for Phase 3 benchmark.")

    t_emb0 = time.perf_counter()
    embedder = LocalEmbedder(offline_mode=True)
    embedder.load()
    _ = embedder.model_revision
    embedder_cold_ms = (time.perf_counter() - t_emb0) * 1000.0

    t_rr0 = time.perf_counter()
    reranker = CrossEncoderReranker(offline_mode=True)
    reranker.load()
    reranker_cold_ms = (time.perf_counter() - t_rr0) * 1000.0

    _, p21_questions, _ = ensure_phase21_dataset(PHASE21_EVAL_DIR)
    p21_eval = [q for q in p21_questions if q.split == "eval"]

    challenge_corpus, challenge_questions, _ = ensure_challenge_dataset(CHALLENGE_DIR)

    schema_name = f"rag_p3bench_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)

        p21_ablation = _run_ablation_on_corpus(
            corpus_dir=PHASE21_EVAL_DIR / "corpus",
            questions=p21_eval,
            store=store,
            embedder=embedder,
            reranker=reranker,
            tenant_id="bench-p21",
            profile="p3-ablation-p21",
        )
        challenge_ablation = _run_ablation_on_corpus(
            corpus_dir=challenge_corpus,
            questions=challenge_questions,
            store=store,
            embedder=embedder,
            reranker=reranker,
            tenant_id="bench-challenge",
            profile="p3-ablation-challenge",
        )
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()

    scalability = run_bm25_scalability_experiment()
    report = {
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
        },
        "models": {
            "embedding_model": embedder.model_name,
            "embedding_revision": embedder.model_revision,
            "embedder_cold_init_ms": round(embedder_cold_ms, 2),
            "reranker_model": reranker.model_name,
            "reranker_revision": reranker.model_revision,
            "reranker_cold_init_ms": round(reranker_cold_ms, 2),
        },
        "phase2_1_regression_ablation": p21_ablation,
        "phase3_challenge_ablation": challenge_ablation,
        "bm25_scalability": scalability,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_phase3_benchmark(), indent=2))
