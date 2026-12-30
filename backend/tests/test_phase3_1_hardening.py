"""Regression tests for Phase 3.1 (Milestones 1–5): cache lifecycle, reuse, scope, RRF, robustness."""

from __future__ import annotations

import math
import os
import threading
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.embeddings.embedder import LocalEmbedder
from app.generation.ollama_client import OllamaResponse
from app.generation.rag_pipeline import answer_from_results, main as rag_main
from app.retrieval.bm25_search import (
    BM25ChunkRecord,
    BM25Index,
    BM25IndexManager,
    tokenize_bm25,
)
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.hybrid_retriever import (
    HybridRetrievalConfig,
    HybridRetriever,
)
from app.retrieval.reranker import CrossEncoderReranker, RerankerError
from app.retrieval.vector_search import SearchResult
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import (
    PgVectorStore,
    StorageError,
    TenantIsolationError,
    connect_pgvector,
)


def _rec(
    cid: str,
    text: str,
    *,
    tenant_id: str = "t1",
    profile: str = "default",
    doc_id: str | None = None,
) -> BM25ChunkRecord:
    return BM25ChunkRecord(
        chunk_id=cid,
        document_id=doc_id or f"doc-{cid}",
        document_name="doc.txt",
        document_version=1,
        tenant_id=tenant_id,
        page_number=1,
        text=text,
        retrieval_profile=profile,
    )


def _res(
    cid: str,
    rank: int | None,
    score: float,
    *,
    tenant_id: str = "t1",
    document_id: str | None = None,
    document_version: int = 1,
    profile: str = "default",
    text: str = "sample text",
    method: str = "dense",
    bm25_rank: int | None = None,
    dense_rank: int | None = None,
    bm25_score: float | None = None,
    dense_score: float | None = None,
) -> SearchResult:
    return SearchResult(
        rank=rank if isinstance(rank, int) and rank >= 1 else 1,
        score=score,
        chunk_id=cid,
        document_id=document_id or f"doc-{cid}",
        document_name="policy.txt",
        document_version=document_version,
        tenant_id=tenant_id,
        page_number=1,
        physical_page_number=1,
        source_location="line 1",
        text=text,
        retrieval_method=method,
        retrieval_profile=profile,
        bm25_rank=bm25_rank,
        dense_rank=dense_rank,
        bm25_score=bm25_score,
        dense_score=dense_score,
    )


class _FakeEmbedder:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model_revision = "rev-abc"
    offline_mode = True

    def embed_query(self, query: str) -> np.ndarray:
        return np.ones(384, dtype=np.float32) / math.sqrt(384)


# ---------------------------------------------------------------------------
# Milestone 1 — BM25 Cache Lifecycle & Concurrency (Unit + Live PostgreSQL)
# ---------------------------------------------------------------------------

def test_m1_concurrent_stale_build_cannot_overwrite_newer_revision() -> None:
    """A slow build started at revision 1 must not overwrite a cached revision 2 index."""
    rev1_started = threading.Event()
    allow_rev1_finish = threading.Event()
    mgr = BM25IndexManager()

    class _TwoSpeedStore:
        def __init__(self) -> None:
            self.rev = 1

        def get_corpus_revision(self, *, tenant_id: str, retrieval_profile: str = "default") -> int:
            return self.rev

        def load_bm25_snapshot(
            self,
            *,
            tenant_id: str,
            retrieval_profile: str = "default",
            include_incomplete: bool = False,
            model_name: str | None = None,
            model_revision: str | None = None,
            strict_profile: bool = True,
        ):
            r = self.rev
            if r == 1:
                rev1_started.set()
                allow_rev1_finish.wait(timeout=5.0)
                return 1, [_rec("old", "old deprecated token", tenant_id=tenant_id, profile=retrieval_profile)]
            return 2, [_rec("new", "fresh active token", tenant_id=tenant_id, profile=retrieval_profile)]

    store = _TwoSpeedStore()
    out_slow: list[BM25Index] = []

    t_slow = threading.Thread(
        target=lambda: out_slow.append(
            mgr.get_or_build(store, tenant_id="t1", retrieval_profile="p1")
        )
    )
    t_slow.start()
    assert rev1_started.wait(timeout=5.0)

    # Corpus advances to rev 2 and another thread builds & caches rev 2.
    store.rev = 2
    idx_fast, hit_fast = mgr.get_or_build_with_status(store, tenant_id="t1", retrieval_profile="p1")
    assert not hit_fast
    assert idx_fast.corpus_revision == 2

    # Now let the slow rev-1 build finish; it MUST NOT overwrite rev 2.
    allow_rev1_finish.set()
    t_slow.join(timeout=5.0)

    cached = mgr.get("t1", "p1", corpus_namespace=f"obj:{id(store)}")
    assert cached is not None
    assert cached.corpus_revision == 2
    assert [r.chunk_id for r in cached.search("fresh")] == ["new"]
    assert cached.search("old") == []


@pytest.mark.integration
@pytest.mark.postgres
def test_m1_live_bm25_revision_invalidation_ingestion_delete_update_rollback_and_isolation(
    tmp_path: Path,
) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    doc_a = tmp_path / "alpha.txt"
    doc_b = tmp_path / "beta.txt"
    doc_t2 = tmp_path / "tenant2.txt"
    doc_a.write_text("ALPHA-SIGMA-100 initial content for tenant one.", encoding="utf-8")
    doc_b.write_text("BETA-OMEGA-200 second document for tenant one.", encoding="utf-8")
    doc_t2.write_text("TENANT2-SECRET-999 isolated document.", encoding="utf-8")

    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_p31m1_{uuid.uuid4().hex[:12]}"
    conn1 = connect_pgvector(db_url)
    conn2 = connect_pgvector(db_url)
    try:
        with conn1.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        with conn2.cursor() as cur:
            cur.execute(f'SET search_path TO "{schema_name}", public;')

        apply_migrations(conn1, dry_run=False)
        store1 = PgVectorStore(conn1)
        store2 = PgVectorStore(conn2)
        mgr = BM25IndexManager()

        # 1. Ingest doc_a and build initial BM25 index (cache miss).
        res_a = store1.ingest_file(doc_a, embedder, tenant_id="t1", retrieval_profile="p1")
        idx1, hit1 = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert not hit1
        assert [r.chunk_id for r in idx1.search("ALPHA-SIGMA-100")] != []
        builds_after_init = mgr.build_count(
            "t1",
            "p1",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
            corpus_namespace=store1.get_corpus_namespace(),
        )
        assert builds_after_init == 1

        # 2. Reuse unchanged index (cache hit).
        idx2, hit2 = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert hit2 is True
        assert idx2 is idx1

        # 3. Duplicate ingestion produces NO revision bump and NO rebuild.
        rev_before_dup = store1.get_corpus_revision(tenant_id="t1", retrieval_profile="p1")
        dup_res = store1.ingest_file(doc_a, embedder, tenant_id="t1", retrieval_profile="p1")
        assert dup_res.status == "skipped"
        assert store1.get_corpus_revision(tenant_id="t1", retrieval_profile="p1") == rev_before_dup
        _, hit_after_dup = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert hit_after_dup is True

        # 4. Ingest doc_t2 in Tenant 2 and profile p2 in Tenant 1 -> t1/p1 cache stays valid!
        store1.ingest_file(doc_t2, embedder, tenant_id="t2", retrieval_profile="p1")
        store1.ingest_file(doc_b, embedder, tenant_id="t1", retrieval_profile="p2")
        assert store1.get_corpus_revision(tenant_id="t1", retrieval_profile="p1") == rev_before_dup
        _, hit_after_other = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert hit_after_other is True

        # 5. Rolled-back mutation on conn2 does NOT advance committed revision or poison cache.
        try:
            with conn2.transaction():
                with conn2.cursor() as cur:
                    cur.execute(
                        "UPDATE chunks SET text = 'ROLLED-BACK-PHANTOM' WHERE tenant_id = 't1' AND retrieval_profile = 'p1';"
                    )
                raise RuntimeError("force rollback")
        except RuntimeError:
            pass
        assert store1.get_corpus_revision(tenant_id="t1", retrieval_profile="p1") == rev_before_dup
        idx_rb, hit_rb = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert hit_rb is True
        assert idx_rb.search("ROLLED-BACK-PHANTOM") == []

        # 6. Ingestion through SEPARATE connection (conn2) triggers automatic rebuild on store1.
        store2.ingest_file(doc_b, embedder, tenant_id="t1", retrieval_profile="p1")
        idx_after_ingest, hit_after_ingest = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert not hit_after_ingest
        assert len(idx_after_ingest.search("BETA-OMEGA-200")) == 1

        # 7. Chunk update through SEPARATE connection triggers rebuild.
        with conn2.transaction():
            with conn2.cursor() as cur:
                cur.execute(
                    """
                    UPDATE chunks
                    SET text = 'UPDATED-ZETA-777 replaced text.'
                    WHERE tenant_id = 't1' AND retrieval_profile = 'p1' AND document_id = %s;
                    """,
                    (res_a.document_id,),
                )
        idx_after_update, hit_after_update = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert not hit_after_update
        assert len(idx_after_update.search("UPDATED-ZETA-777")) == 1
        assert idx_after_update.search("ALPHA-SIGMA-100") == []

        # 8. Extraction status change excludes document after committed update.
        with conn2.transaction():
            with conn2.cursor() as cur:
                cur.execute(
                    """
                    UPDATE documents
                    SET extraction_status = 'partial'
                    WHERE tenant_id = 't1' AND document_id = %s;
                    """,
                    (res_a.document_id,),
                )
        idx_after_status, hit_after_status = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            include_incomplete=False,
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert not hit_after_status
        assert idx_after_status.search("UPDATED-ZETA-777") == []

        # include_incomplete=True sees it without contaminating include_incomplete=False cache!
        idx_inc, _ = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            include_incomplete=True,
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert len(idx_inc.search("UPDATED-ZETA-777")) == 1
        idx_strict_again, hit_strict = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            include_incomplete=False,
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert hit_strict is True
        assert idx_strict_again.search("UPDATED-ZETA-777") == []

        # 9. Document deletion through separate connection removes document from BM25 results.
        deleted = store2.delete_document(tenant_id="t1", document_id=res_a.document_id)
        assert deleted == 1
        idx_after_del, hit_after_del = mgr.get_or_build_with_status(
            store1,
            tenant_id="t1",
            retrieval_profile="p1",
            include_incomplete=True,
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        assert not hit_after_del
        assert idx_after_del.search("UPDATED-ZETA-777") == []
        assert len(idx_after_del.search("BETA-OMEGA-200")) == 1
    finally:
        with conn1.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn1.commit()
        conn1.close()
        conn2.close()


# ---------------------------------------------------------------------------
# Milestone 2 — Retriever & Cross-Encoder Model Reuse
# ---------------------------------------------------------------------------

def test_m2_retriever_reuses_reranker_and_skips_in_non_rerank_modes() -> None:
    factory_calls = 0

    class _FakeCE:
        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            return [1.0 for _ in pairs]

    def _factory() -> CrossEncoderReranker:
        nonlocal factory_calls
        factory_calls += 1
        return CrossEncoderReranker(model=_FakeCE())

    store = MagicMock()
    store.get_corpus_revision.return_value = 1
    store.load_bm25_snapshot.return_value = (1, [_rec("c1", "alpha beta")])
    store.search_similar.return_value = [_res("c1", 1, 0.9, method="dense")]

    retriever = HybridRetriever(store, _FakeEmbedder(), reranker_factory=_factory)  # type: ignore[arg-type]

    # Dense, BM25, and hybrid modes MUST NOT construct the reranker.
    out_dense = retriever.retrieve("alpha", tenant_id="t1", config=HybridRetrievalConfig(mode="dense"))
    assert out_dense.diagnostics.mode == "dense"
    assert out_dense.diagnostics.dense_count == 1
    assert out_dense.diagnostics.returned_count == 1
    retriever.retrieve("alpha", tenant_id="t1", config=HybridRetrievalConfig(mode="bm25"))
    retriever.retrieve("alpha", tenant_id="t1", config=HybridRetrievalConfig(mode="hybrid"))
    assert factory_calls == 0

    # Two hybrid_rerank queries MUST invoke the factory only ONCE.
    retriever.retrieve("alpha", tenant_id="t1", config=HybridRetrievalConfig(mode="hybrid_rerank"))
    retriever.retrieve("beta", tenant_id="t1", config=HybridRetrievalConfig(mode="hybrid_rerank"))
    assert factory_calls == 1

    # Replacing the store via with_store() preserves the shared reranker and BM25 manager.
    store2 = MagicMock()
    store2.get_corpus_revision.return_value = 1
    store2.search_similar.return_value = [_res("c1", 1, 0.9, method="dense")]
    retriever2 = retriever.with_store(store2)
    assert retriever2.store is store2
    assert retriever2.bm25_manager is retriever.bm25_manager
    assert retriever2.reranker is retriever.reranker


def test_m2_concurrent_reranker_load_executes_once() -> None:
    load_calls = 0
    barrier = threading.Barrier(4)

    class _SlowFakeCE:
        def __init__(self, *args, **kwargs) -> None:
            nonlocal load_calls
            time.sleep(0.05)
            load_calls += 1

        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            return [0.5 for _ in pairs]

    with patch("sentence_transformers.CrossEncoder", _SlowFakeCE):
        reranker = CrossEncoderReranker(offline_mode=True)

        def _worker():
            barrier.wait(timeout=5.0)
            reranker.load()

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

    assert load_calls == 1
    assert reranker.load_count == 1


def test_m2_cli_demo_reuses_single_hybrid_retriever() -> None:
    seen_retrievers: list[int] = []

    def _fake_run(query, **kwargs):
        seen_retrievers.append(id(kwargs.get("hybrid_retriever")))
        return MagicMock(
            query=query,
            status=MagicMock(),
            abstained=True,
            citations=(),
            unknown_citations=(),
            retrieved=(),
            model="fake",
            retrieval_ms=1.0,
            generation_ms=1.0,
            error=None,
            validation_reason=None,
            answer="Insufficient evidence.",
            retrieval_diagnostics=None,
        )

    fake_conn = MagicMock()
    with (
        patch("app.generation.rag_pipeline.connect_pgvector", return_value=fake_conn),
        patch("app.generation.rag_pipeline.get_database_url", return_value="postgresql://x"),
        patch("app.generation.rag_pipeline.LocalEmbedder", return_value=_FakeEmbedder()),
        patch("app.generation.rag_pipeline.OllamaClient", return_value=MagicMock(model="fake")),
        patch("app.generation.rag_pipeline.run_pgvector_rag", side_effect=_fake_run),
        patch("app.generation.rag_pipeline.format_rag_answer", return_value="ok"),
        patch("sys.argv", ["rag_pipeline", "--tenant-id", "t1", "--demo"]),
    ):
        rag_main()

    assert len(seen_retrievers) >= 2
    assert len(set(seen_retrievers)) == 1


# ---------------------------------------------------------------------------
# Milestone 3 — Sparse & Dense Scope Alignment
# ---------------------------------------------------------------------------

def test_m3_bm25_cache_key_isolates_incomplete_and_model_revision() -> None:
    mgr = BM25IndexManager()
    mgr.upsert_chunks(
        [_rec("c1", "incomplete draft token", profile="p1")],
        tenant_id="t1",
        retrieval_profile="p1",
        include_incomplete=True,
        model_name="m",
        model_revision="r1",
    )
    assert (
        mgr.get(
            "t1",
            "p1",
            include_incomplete=False,
            model_name="m",
            model_revision="r1",
        )
        is None
    )
    assert (
        mgr.get(
            "t1",
            "p1",
            include_incomplete=True,
            model_name="m",
            model_revision="r2",
        )
        is None
    )


def test_m3_generation_boundary_rejects_mismatched_profile() -> None:
    llm = MagicMock()
    llm.model = "fake"
    llm.chat.return_value = OllamaResponse(text="ok [S1]", model="fake", total_duration_ms=1.0)
    wrong_profile_res = [_res("c1", 1, 0.9, tenant_id="t1", profile="profile-b")]
    with pytest.raises(TenantIsolationError, match="retrieval_profile"):
        answer_from_results(
            "question?",
            wrong_profile_res,
            llm,
            tenant_id="t1",
            retrieval_profile="profile-a",
        )
    llm.chat.assert_not_called()


@pytest.mark.integration
@pytest.mark.postgres
def test_m3_live_bm25_rejects_incompatible_profile_configs(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    from app.ingestion.chunkers import ChunkerConfig

    doc = tmp_path / "mixed.txt"
    doc.write_text("Shared profile consistency test document.", encoding="utf-8")

    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_p31m3_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)

        store.ingest_file(
            doc,
            embedder,
            tenant_id="t-m3",
            retrieval_profile="mixed-prof",
            chunker_config=ChunkerConfig(strategy="fixed", chunk_size=500, chunk_overlap=50),
        )
        store.ingest_file(
            doc,
            embedder,
            tenant_id="t-m3",
            retrieval_profile="mixed-prof",
            chunker_config=ChunkerConfig(strategy="token", max_tokens=120, token_overlap=16),
        )

        with pytest.raises(StorageError, match="Incompatible indexing configurations"):
            store.load_bm25_chunks(
                tenant_id="t-m3",
                retrieval_profile="mixed-prof",
                model_name=embedder.model_name,
                model_revision=embedder.model_revision,
            )
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()


# ---------------------------------------------------------------------------
# Milestone 4 — Hardened Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def test_m4_rrf_deduplicates_within_each_list_and_keeps_best_rank() -> None:
    bm25_dupes = [
        _res("A", 3, 2.0, bm25_rank=3, bm25_score=2.0, method="bm25"),
        _res("A", 1, 5.0, bm25_rank=1, bm25_score=5.0, method="bm25"),
        _res("A", 2, 3.0, bm25_rank=2, bm25_score=3.0, method="bm25"),
    ]
    dense_dupes = [
        _res("B", 2, 0.7, dense_rank=2, dense_score=0.7, method="dense"),
        _res("B", 2, 0.9, dense_rank=2, dense_score=0.9, method="dense"),
    ]
    fused = reciprocal_rank_fusion(bm25_dupes, dense_dupes, k=60, top_k=5)
    assert [r.chunk_id for r in fused] == ["A", "B"]
    assert fused[0].rrf_score == pytest.approx(1.0 / 61.0, rel=1e-9)
    assert fused[0].bm25_rank == 1
    assert fused[0].bm25_score == pytest.approx(5.0)
    assert fused[1].rrf_score == pytest.approx(1.0 / 62.0, rel=1e-9)
    assert fused[1].dense_score == pytest.approx(0.9)


def test_m4_rrf_rejects_invalid_ranks_non_finite_scores_and_conflicting_metadata() -> None:
    with pytest.raises(ValueError, match="rank"):
        reciprocal_rank_fusion([_res("A", 1, 1.0, bm25_rank=0, method="bm25")], [])
    with pytest.raises(ValueError, match="rank"):
        reciprocal_rank_fusion([], [_res("A", 1, 1.0, dense_rank=-2, method="dense")])
    with pytest.raises(ValueError, match="Non-finite"):
        reciprocal_rank_fusion([_res("A", 1, float("nan"), method="bm25")], [])
    with pytest.raises(ValueError, match="Non-finite"):
        reciprocal_rank_fusion([], [_res("A", 1, float("inf"), method="dense")])
    with pytest.raises(TenantIsolationError, match="tenant_id"):
        reciprocal_rank_fusion(
            [_res("A", 1, 1.0, tenant_id="t1", method="bm25")],
            [_res("A", 1, 0.9, tenant_id="t2", method="dense")],
        )
    with pytest.raises(ValueError, match="document_id"):
        reciprocal_rank_fusion(
            [_res("A", 1, 1.0, document_id="d1", method="bm25")],
            [_res("A", 1, 0.9, document_id="d2", method="dense")],
        )
    with pytest.raises(ValueError, match="retrieval_profile"):
        reciprocal_rank_fusion(
            [_res("A", 1, 1.0, profile="p1", method="bm25")],
            [_res("A", 1, 0.9, profile="p2", method="dense")],
        )


# ---------------------------------------------------------------------------
# Milestone 5 — Cross-Encoder & BM25 Edge Cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_output",
    [
        [1.0],  # wrong count
        [float("nan"), 1.0],  # NaN
        [float("inf"), 1.0],  # +inf
        [float("-inf"), 1.0],  # -inf
        np.array([[1.0, 2.0], [3.0, 4.0]]),  # invalid 2D shape
        [[1.0], "bad"],  # ragged output
    ],
)
def test_m5_reranker_handles_invalid_outputs_safely(bad_output) -> None:
    cands = [_res("c1", 1, 0.5), _res("c2", 2, 0.4)]

    class _BadCE:
        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            return bad_output

    fb = CrossEncoderReranker(model=_BadCE(), fallback_on_error=True)
    out = fb.rerank("query", cands, top_k=2)
    assert out.fallback_used is True
    assert out.error is not None
    assert [r.chunk_id for r in out.results] == ["c1", "c2"]

    strict = CrossEncoderReranker(model=_BadCE(), fallback_on_error=False)
    with pytest.raises(RerankerError):
        strict.rerank("query", cands, top_k=2)


def test_m5_reranker_empty_and_truncation_reporting() -> None:
    class _CountingCE:
        def __init__(self) -> None:
            self.called = False

        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            self.called = True
            return [0.5 for _ in pairs]

    ce = _CountingCE()
    reranker = CrossEncoderReranker(model=ce, max_length=16)
    assert reranker.rerank("query", [], top_k=2).results == ()
    assert ce.called is False

    long_cand = _res("c1", 1, 0.5, text="word " * 200)
    out = reranker.rerank("query", [long_cand], top_k=1)
    assert out.truncated_pairs == 1
    assert not out.fallback_used


def test_m5_bm25_tokenless_corpus_whitespace_and_unicode() -> None:
    idx = BM25Index([_rec("c1", "... --- !!!"), _rec("c2", "   \n\t  ")], tenant_id="t1")
    assert idx.search("anything") == []
    assert idx.search("   ") == []

    uni_tokens = tokenize_bm25("Café naïve SEV-1 ERR-PGV-409")
    assert "café" in uni_tokens
    assert "naïve" in uni_tokens
    assert "sev-1" in uni_tokens
    assert "err-pgv-409" in uni_tokens

