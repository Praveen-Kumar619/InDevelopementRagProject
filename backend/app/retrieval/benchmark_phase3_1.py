"""Phase 3.1 regression benchmark and BM25/cross-encoder lifecycle experiment."""

from __future__ import annotations

import json
import os
import platform
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from app.embeddings.embedder import LocalEmbedder
from app.ingestion.benchmark import (
    DEFAULT_EVAL_DIR as PHASE21_EVAL_DIR,
    ensure_eval_dataset as ensure_phase21_dataset,
)
from app.retrieval.benchmark_phase3 import (
    CHALLENGE_DIR,
    _run_ablation_on_corpus,
    ensure_challenge_dataset,
    run_bm25_scalability_experiment,
)
from app.retrieval.bm25_search import BM25IndexManager
from app.retrieval.hybrid_retriever import HybridRetrievalConfig, HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_PATH = REPO_ROOT / "docs" / "phase3_1_benchmark_results.json"


def run_lifecycle_experiment(
    *,
    store: PgVectorStore,
    embedder: LocalEmbedder,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Measure cold/warm BM25 build, revision-check overhead, invalidation rebuilds, and reranker reuse."""
    tenant = "life-t1"
    profile = "life-p1"
    doc_paths: list[Path] = []
    for i in range(1, 6):
        p = tmp_dir / f"life_doc_{i}.txt"
        p.write_text(
            f"Lifecycle Document {i}\n"
            f"Policy CODE-LIFE-{i}00 defines compliance rule number {i} for enterprise teams.\n",
            encoding="utf-8",
        )
        doc_paths.append(p)
        store.ingest_file(p, embedder, tenant_id=tenant, retrieval_profile=profile)

    mgr = BM25IndexManager()

    # 1. Cold BM25 build
    t0 = time.perf_counter()
    idx_cold, hit_cold = mgr.get_or_build_with_status(
        store,
        tenant_id=tenant,
        retrieval_profile=profile,
        model_name=embedder.model_name,
        model_revision=embedder.model_revision,
    )
    cold_bm25_build_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Warm BM25 retrieval + revision-check overhead (20 calls)
    warm_times: list[float] = []
    rev_check_times: list[float] = []
    for _ in range(20):
        tr = time.perf_counter()
        store.get_corpus_revision(tenant_id=tenant, retrieval_profile=profile)
        rev_check_times.append((time.perf_counter() - tr) * 1000.0)

        tw = time.perf_counter()
        idx_w, hit_w = mgr.get_or_build_with_status(
            store,
            tenant_id=tenant,
            retrieval_profile=profile,
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        idx_w.search("CODE-LIFE-200", top_k=5)
        warm_times.append((time.perf_counter() - tw) * 1000.0)
        assert hit_w is True

    # 3. Rebuild after new document ingestion
    new_doc = tmp_dir / "life_doc_6.txt"
    new_doc.write_text(
        "Lifecycle Document 6\nNew policy ZEPPELIN-999 added dynamically.\n",
        encoding="utf-8",
    )
    res_new = store.ingest_file(new_doc, embedder, tenant_id=tenant, retrieval_profile=profile)
    t_ing = time.perf_counter()
    idx_ing, hit_ing = mgr.get_or_build_with_status(
        store,
        tenant_id=tenant,
        retrieval_profile=profile,
        model_name=embedder.model_name,
        model_revision=embedder.model_revision,
    )
    rebuild_after_ingest_ms = (time.perf_counter() - t_ing) * 1000.0
    assert hit_ing is False
    assert len(idx_ing.search("ZEPPELIN-999")) == 1

    # 4. Rebuild after document deletion
    store.delete_document(tenant_id=tenant, document_id=res_new.document_id)
    t_del = time.perf_counter()
    idx_del, hit_del = mgr.get_or_build_with_status(
        store,
        tenant_id=tenant,
        retrieval_profile=profile,
        model_name=embedder.model_name,
        model_revision=embedder.model_revision,
    )
    rebuild_after_delete_ms = (time.perf_counter() - t_del) * 1000.0
    assert hit_del is False
    assert idx_del.search("ZEPPELIN-999") == []

    # 5. Cold cross-encoder init + warm sequential reranking on one shared HybridRetriever
    shared_reranker = CrossEncoderReranker(offline_mode=True)
    retriever = HybridRetriever(store, embedder, bm25_manager=mgr, reranker=shared_reranker)
    cfg = HybridRetrievalConfig(mode="hybrid_rerank", top_k=5, retrieval_profile=profile)

    t_first = time.perf_counter()
    out_first = retriever.retrieve("CODE-LIFE-300 compliance", tenant_id=tenant, config=cfg)
    first_hybrid_rerank_ms = (time.perf_counter() - t_first) * 1000.0

    warm_rerank_totals: list[float] = []
    warm_rerank_only: list[float] = []
    for i in range(1, 5):
        tq = time.perf_counter()
        out_q = retriever.retrieve(f"CODE-LIFE-{i}00 compliance", tenant_id=tenant, config=cfg)
        warm_rerank_totals.append((time.perf_counter() - tq) * 1000.0)
        warm_rerank_only.append(out_q.diagnostics.rerank_ms)

    return {
        "cold_bm25_build_ms": round(cold_bm25_build_ms, 2),
        "cold_cache_hit": hit_cold,
        "initial_corpus_revision": idx_cold.corpus_revision,
        "warm_bm25_retrieval_mean_ms": round(float(np.mean(warm_times)), 3),
        "revision_check_mean_ms": round(float(np.mean(rev_check_times)), 3),
        "rebuild_after_ingest_ms": round(rebuild_after_ingest_ms, 2),
        "rebuild_after_delete_ms": round(rebuild_after_delete_ms, 2),
        "reranker_load_count": shared_reranker.load_count,
        "cold_cross_encoder_init_ms": round(out_first.diagnostics.reranker_init_ms, 2),
        "first_hybrid_rerank_total_ms": round(first_hybrid_rerank_ms, 2),
        "warm_hybrid_rerank_total_mean_ms": round(float(np.mean(warm_rerank_totals)), 2),
        "warm_rerank_stage_mean_ms": round(float(np.mean(warm_rerank_only)), 2),
        "final_corpus_revision": idx_del.corpus_revision,
    }


def run_phase3_1_benchmark(output_path: Path = DEFAULT_RESULTS_PATH) -> dict[str, Any]:
    import tempfile

    db_url = os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL or TEST_DATABASE_URL must be set for Phase 3.1 benchmark.")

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

    schema_name = f"rag_p31bench_{uuid.uuid4().hex[:12]}"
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
            profile="p31-ablation-p21",
        )
        challenge_ablation = _run_ablation_on_corpus(
            corpus_dir=challenge_corpus,
            questions=challenge_questions,
            store=store,
            embedder=embedder,
            reranker=reranker,
            tenant_id="bench-challenge",
            profile="p31-ablation-challenge",
        )
        with tempfile.TemporaryDirectory() as tmp:
            lifecycle = run_lifecycle_experiment(
                store=store,
                embedder=embedder,
                tmp_dir=Path(tmp),
            )
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()

    scalability = run_bm25_scalability_experiment()
    report = {
        "phase": "3.1",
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
        "lifecycle_experiment": lifecycle,
        "bm25_scalability": scalability,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_phase3_1_benchmark(), indent=2))

