"""Reproducible Phase 8 benchmark runner: ingestion, retrieval ablation & concurrent API load test.

Usage (PowerShell):
  $env:PYTHONPATH="backend"
  python -m app.benchmarking.runner --num-docs 50 --out-dir artifacts/phase8_bench
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.benchmarking.corpus import BenchmarkQuery, CorpusDocSpec, generate_benchmark_corpus
from app.benchmarking.metrics import (
    capture_resource_snapshot,
    get_postgres_sizes,
    hit_rate_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.embeddings.embedder import LocalEmbedder
from app.retrieval.hybrid_retriever import HybridRetrievalConfig, HybridRetriever
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector


def _run_ingestion_checkpoints(
    store: PgVectorStore,
    embedder: LocalEmbedder,
    corpus_dir: Path,
    specs: list[CorpusDocSpec],
    schema_name: str,
) -> list[dict[str, Any]]:
    checkpoints = [c for c in (10, 25, 50, 100) if c <= len(specs)]
    if not checkpoints or checkpoints[-1] != len(specs):
        checkpoints.append(len(specs))

    results: list[dict[str, Any]] = []
    ingested = 0
    total_chunks = 0
    total_pages = 0
    total_dups = 0
    total_failed = 0
    t_start = time.perf_counter()

    for target in checkpoints:
        batch = specs[ingested:target]
        for spec in batch:
            try:
                res = store.ingest_file(
                    corpus_dir / spec.filename,
                    embedder,
                    tenant_id=spec.tenant_id,
                    retrieval_profile="bench",
                )
                if res.status in ("skipped", "duplicate"):
                    total_dups += 1
                else:
                    total_pages += res.page_count
                    total_chunks += res.chunk_count
            except Exception:
                total_failed += 1
            ingested += 1
        elapsed = max(0.001, time.perf_counter() - t_start)
        snap = capture_resource_snapshot()
        db_sizes = get_postgres_sizes(store._conn, schema_name=schema_name)
        with store._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents;")
            db_docs = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM document_pages;")
            db_pages = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL;")
            db_embeddings = int(cur.fetchone()[0])
        results.append(
            {
                "docs_attempted": ingested,
                "docs_indexed": ingested - total_failed - total_dups,
                "duplicates": total_dups,
                "failed": total_failed,
                "total_pages": total_pages,
                "total_chunks": total_chunks,
                "verified_db_documents": db_docs,
                "verified_db_pages": db_pages,
                "verified_db_embeddings": db_embeddings,
                "cumulative_seconds": round(elapsed, 2),
                "docs_per_min": round(((ingested - total_failed - total_dups) / elapsed) * 60.0, 2),
                "chunks_per_sec": round(total_chunks / elapsed, 2),
                "resources": snap.to_dict(),
                "postgres_sizes": db_sizes,
            }
        )
    return results


def _run_retrieval_ablation(
    retriever: HybridRetriever,
    queries: list[BenchmarkQuery],
    *,
    modes: tuple[str, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank"),
) -> dict[str, Any]:
    answerable = [q for q in queries if q.answerable and q.relevant_filenames]
    out: dict[str, Any] = {}
    for mode in modes:
        latencies: list[float] = []
        p3, p5, p10 = [], [], []
        r3, r5, r10 = [], [], []
        h3, h5, h10 = [], [], []
        mrrs, n3, n5, n10 = [], [], [], []
        cfg = HybridRetrievalConfig(
            mode=mode,  # type: ignore[arg-type]
            top_k=10,
            bm25_k=20,
            dense_k=20,
            fused_k=20,
            retrieval_profile="bench",
        )
        # Warm-up query to separate cold-start from warm measurements.
        if answerable:
            t_cold = time.perf_counter()
            retriever.retrieve(answerable[0].query, tenant_id=answerable[0].tenant_id, config=cfg)
            cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 2)
        else:
            cold_ms = 0.0

        for q in answerable:
            t0 = time.perf_counter()
            res = retriever.retrieve(q.query, tenant_id=q.tenant_id, config=cfg)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            retrieved_names = [r.document_name for r in res.results]
            # Deduplicate doc names preserving first rank so multi-chunk docs don't inflate P@K.
            dedup_docs: list[str] = []
            seen: set[str] = set()
            for name in retrieved_names:
                if name not in seen:
                    dedup_docs.append(name)
                    seen.add(name)
            rel = set(q.relevant_filenames)
            p3.append(precision_at_k(dedup_docs, rel, 3))
            p5.append(precision_at_k(dedup_docs, rel, 5))
            p10.append(precision_at_k(dedup_docs, rel, 10))
            r3.append(recall_at_k(dedup_docs, rel, 3))
            r5.append(recall_at_k(dedup_docs, rel, 5))
            r10.append(recall_at_k(dedup_docs, rel, 10))
            h3.append(hit_rate_at_k(dedup_docs, rel, 3))
            h5.append(hit_rate_at_k(dedup_docs, rel, 5))
            h10.append(hit_rate_at_k(dedup_docs, rel, 10))
            mrrs.append(reciprocal_rank(dedup_docs, rel, 10))
            n3.append(ndcg_at_k(dedup_docs, rel, 3))
            n5.append(ndcg_at_k(dedup_docs, rel, 5))
            n10.append(ndcg_at_k(dedup_docs, rel, 10))

        n = max(1, len(answerable))
        out[mode] = {
            "answerable_queries": len(answerable),
            "precision_at_3": round(sum(p3) / n, 4),
            "precision_at_5": round(sum(p5) / n, 4),
            "precision_at_10": round(sum(p10) / n, 4),
            "recall_at_3": round(sum(r3) / n, 4),
            "recall_at_5": round(sum(r5) / n, 4),
            "recall_at_10": round(sum(r10) / n, 4),
            "hit_rate_at_3": round(sum(h3) / n, 4),
            "hit_rate_at_5": round(sum(h5) / n, 4),
            "hit_rate_at_10": round(sum(h10) / n, 4),
            "mrr_at_10": round(sum(mrrs) / n, 4),
            "ndcg_at_3": round(sum(n3) / n, 4),
            "ndcg_at_5": round(sum(n5) / n, 4),
            "ndcg_at_10": round(sum(n10) / n, 4),
            "cold_start_ms": cold_ms,
            "mean_latency_ms": round(sum(latencies) / n, 2),
            "p50_latency_ms": percentile(latencies, 50),
            "p95_latency_ms": percentile(latencies, 95),
        }
    return out


def _run_concurrent_retrieval_load(
    db_url: str,
    schema_name: str,
    embedder: LocalEmbedder,
    queries: list[BenchmarkQuery],
    *,
    concurrency_levels: tuple[int, ...] = (1, 5, 10),
    requests_per_level: int = 20,
) -> list[dict[str, Any]]:
    answerable = [q for q in queries if q.answerable]
    results: list[dict[str, Any]] = []
    for conc in concurrency_levels:
        latencies: list[float] = []
        errors = 0
        t_start = time.perf_counter()

        def _worker(idx: int) -> float:
            q = answerable[idx % len(answerable)]
            conn = connect_pgvector(db_url)
            try:
                with conn.cursor() as cur:
                    cur.execute(f'SET search_path TO "{schema_name}", public;')
                ret = HybridRetriever(PgVectorStore(conn), embedder)
                t0 = time.perf_counter()
                ret.retrieve(
                    q.query,
                    tenant_id=q.tenant_id,
                    config=HybridRetrievalConfig(mode="hybrid", top_k=5, retrieval_profile="bench"),
                )
                return (time.perf_counter() - t0) * 1000.0
            finally:
                conn.close()

        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(_worker, i) for i in range(requests_per_level)]
            for fut in as_completed(futs):
                try:
                    latencies.append(fut.result())
                except Exception:
                    errors += 1

        duration = max(0.001, time.perf_counter() - t_start)
        results.append(
            {
                "concurrency": conc,
                "requests_total": requests_per_level,
                "succeeded": len(latencies),
                "failed": errors,
                "duration_sec": round(duration, 2),
                "rps": round(len(latencies) / duration, 2),
                "p50_ms": percentile(latencies, 50),
                "p95_ms": percentile(latencies, 95),
                "resources": capture_resource_snapshot().to_dict(),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8 reproducible isolated-schema benchmarks.")
    parser.add_argument("--num-docs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--out-dir", default="artifacts/phase8_bench")
    args = parser.parse_args()

    db_url = args.database_url or os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not db_url:
        raise SystemExit("TEST_DATABASE_URL or DATABASE_URL is required.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = f"rag_p8b_{uuid.uuid4().hex[:10]}"
    embedder = LocalEmbedder(offline_mode=True)

    with tempfile.TemporaryDirectory(prefix="rag_p8_corpus_") as tmp:
        corpus_dir = Path(tmp)
        specs, queries = generate_benchmark_corpus(corpus_dir, num_docs=args.num_docs, seed=args.seed)

        conn = connect_pgvector(db_url)
        try:
            with conn.cursor() as cur:
                cur.execute(f'CREATE SCHEMA "{schema}";')
                cur.execute(f'SET search_path TO "{schema}", public;')
            apply_migrations(conn, dry_run=False)
            store = PgVectorStore(conn)
            ingestion = _run_ingestion_checkpoints(store, embedder, corpus_dir, specs, schema)
            retriever = HybridRetriever(store, embedder)
            retrieval = _run_retrieval_ablation(retriever, queries)
            load = _run_concurrent_retrieval_load(db_url, schema, embedder, queries)

            report = {
                "phase": "8",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "synthetic": True,
                "seed": args.seed,
                "num_docs": args.num_docs,
                "num_queries": len(queries),
                "models": {
                    "embedding_model": embedder.model_name,
                    "embedding_revision": embedder.model_revision,
                },
                "ingestion_checkpoints": ingestion,
                "retrieval_ablation": retrieval,
                "concurrent_retrieval_load": load,
            }
            (out_dir / "phase8_benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

            with (out_dir / "phase8_retrieval_ablation.csv").open("w", newline="", encoding="utf-8") as f:
                cols = ["mode", "answerable_queries", "precision_at_5", "recall_at_5", "hit_rate_at_5", "mrr_at_10", "ndcg_at_5", "ndcg_at_10", "cold_start_ms", "mean_latency_ms", "p50_latency_ms", "p95_latency_ms"]
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for mode, vals in retrieval.items():
                    row = {"mode": mode}
                    for c in cols[1:]:
                        row[c] = vals.get(c)
                    w.writerow(row)
            print(json.dumps(report, indent=2))
        finally:
            with conn.cursor() as cur:
                cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE;')
            conn.commit()
            conn.close()


if __name__ == "__main__":
    main()

