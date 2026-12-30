"""Unit and integration tests for Phase 3 Milestones 2-6 (BM25, RRF, Reranker, Hybrid RAG)."""

import os
import uuid
from pathlib import Path

import pytest

from app.embeddings.embedder import LocalEmbedder
from app.generation.ollama_client import OllamaResponse
from app.generation.rag_pipeline import AnswerStatus, run_pgvector_rag
from app.retrieval.bm25_search import BM25ChunkRecord, BM25Index, BM25IndexManager, tokenize_bm25
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.hybrid_retriever import (
    HybridRetrievalConfig,
    HybridRetriever,
    LangChainRetrieverAdapter,
)
from app.retrieval.reranker import CrossEncoderReranker, RerankerError
from app.retrieval.vector_search import SearchResult
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, TenantIsolationError, connect_pgvector


def _chunk(
    cid: str,
    text: str,
    *,
    tenant_id: str = "t1",
    profile: str = "default",
    doc_name: str = "doc.pdf",
    phys_page: int = 1,
) -> BM25ChunkRecord:
    return BM25ChunkRecord(
        chunk_id=cid,
        document_id=f"doc-{cid}",
        document_name=doc_name,
        document_version=1,
        tenant_id=tenant_id,
        page_number=phys_page,
        physical_page_number=phys_page,
        source_location=f"page {phys_page}",
        text=text,
        retrieval_profile=profile,
    )


def _res(cid: str, rank: int, score: float, *, text: str = "sample", method: str = "dense") -> SearchResult:
    return SearchResult(
        rank=rank,
        score=score,
        chunk_id=cid,
        document_id=f"doc-{cid}",
        document_name="policy.pdf",
        document_version=1,
        tenant_id="t1",
        page_number=1,
        physical_page_number=1,
        source_location="page 1",
        text=text,
        retrieval_method=method,
    )


# --- Milestone 2: BM25 tests ---

def test_bm25_exact_identifiers_empty_and_no_match() -> None:
    chunks = [
        _chunk("c1", "Use FIDO2 hardware keys for production SSH and SEV-1 alerts."),
        _chunk("c2", "Annual leave is 18 days per year for full-time employees."),
        _chunk("c3", "SOC2 Type II report is required for vendor onboarding."),
    ]
    idx = BM25Index(chunks, tenant_id="t1", retrieval_profile="default")

    assert tokenize_bm25("SEV-1 FIDO2") == ["sev-1", "sev", "1", "fido2"]
    hits = idx.search("SEV-1 FIDO2", top_k=2)
    assert len(hits) == 1
    assert hits[0].chunk_id == "c1"
    assert hits[0].retrieval_method == "bm25"
    assert hits[0].bm25_rank == 1

    assert idx.search("", top_k=3) == []
    assert idx.search("helicopter", top_k=3) == []

    empty_idx = BM25Index([], tenant_id="t1", retrieval_profile="default")
    assert empty_idx.search("FIDO2") == []


def test_bm25_tenant_profile_isolation_and_lifecycle() -> None:
    with pytest.raises(TenantIsolationError):
        BM25Index([_chunk("c1", "secret", tenant_id="t2")], tenant_id="t1")
    with pytest.raises(ValueError, match="Cross-profile"):
        BM25Index([_chunk("c1", "secret", profile="other")], tenant_id="t1", retrieval_profile="default")

    mgr = BM25IndexManager()
    idx1 = mgr.upsert_chunks([_chunk("c1", "FIDO2 SSH access", profile="p1")], tenant_id="t1", retrieval_profile="p1")
    assert idx1.search("FIDO2")[0].chunk_id == "c1"

    mgr.upsert_chunks([_chunk("c2", "FIDO2 VPN access", profile="p1")], tenant_id="t1", retrieval_profile="p1")
    assert len(mgr.get("t1", "p1").search("FIDO2")) == 2

    mgr.remove_document("doc-c1", tenant_id="t1", retrieval_profile="p1")
    remaining = mgr.get("t1", "p1").search("FIDO2")
    assert [r.chunk_id for r in remaining] == ["c2"]

    mgr.invalidate("t1", "p1")
    assert mgr.get("t1", "p1") is None


# --- Milestone 4: RRF tests ---

def test_rrf_handcrafted_scores_overlap_disjoint_ties_and_empty() -> None:
    bm25 = [_res("A", 1, 5.0, method="bm25"), _res("B", 2, 3.0, method="bm25")]
    dense = [_res("B", 1, 0.9, method="dense"), _res("C", 2, 0.8, method="dense")]

    fused = reciprocal_rank_fusion(bm25, dense, k=60, top_k=5)
    # B appears in both: 1/62 + 1/61 = 0.03252247...
    # A only bm25 rank 1: 1/61 = 0.01639344...
    # C only dense rank 2: 1/62 = 0.01612903...
    assert [r.chunk_id for r in fused] == ["B", "A", "C"]
    assert fused[0].rrf_score == pytest.approx(1.0 / 62 + 1.0 / 61, rel=1e-6)
    assert fused[0].bm25_rank == 2 and fused[0].dense_rank == 1
    assert fused[1].rrf_score == pytest.approx(1.0 / 61, rel=1e-6)
    assert fused[1].dense_rank is None
    assert fused[2].bm25_rank is None

    # Tie-breaking by chunk_id when scores are equal
    tied = reciprocal_rank_fusion([_res("Z", 1, 1.0)], [_res("A", 1, 0.5)], k=60)
    assert [r.chunk_id for r in tied] == ["A", "Z"]
    assert reciprocal_rank_fusion([], [], k=60) == []


# --- Milestone 5: Reranker tests (mocked & fallback) ---

def test_cross_encoder_reranker_mocked_and_fallback() -> None:
    cands = [
        _res("c1", 1, 0.03, text="Unrelated mention of policy."),
        _res("c2", 2, 0.02, text="Employees receive 18 days annual leave."),
    ]

    class _FakeCrossEncoder:
        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            return [-2.5, 4.2]

    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())
    out = reranker.rerank("How many annual leave days?", cands, top_k=2)
    assert not out.fallback_used
    assert [r.chunk_id for r in out.results] == ["c2", "c1"]
    assert out.results[0].rerank_score == pytest.approx(4.2)
    assert out.results[0].retrieval_method == "hybrid_rerank"

    class _BrokenCrossEncoder:
        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            raise RuntimeError("model crash")

    fb_reranker = CrossEncoderReranker(model=_BrokenCrossEncoder(), fallback_on_error=True)
    fb_out = fb_reranker.rerank("query", cands, top_k=2)
    assert fb_out.fallback_used is True
    assert [r.chunk_id for r in fb_out.results] == ["c1", "c2"]

    strict_reranker = CrossEncoderReranker(model=_BrokenCrossEncoder(), fallback_on_error=False)
    with pytest.raises(RerankerError):
        strict_reranker.rerank("query", cands, top_k=2)


# --- Milestone 3 & 6: Live PostgreSQL + Hybrid + Reranker + RAG tests ---

@pytest.mark.reranker
def test_live_cross_encoder_reranker_scores_relevant_chunk_higher() -> None:
    reranker = CrossEncoderReranker(offline_mode=False)
    cands = [
        _res("c1", 1, 0.03, text="Office coffee machines are cleaned every Friday."),
        _res("c2", 2, 0.02, text="Full-time employees receive 18 days of paid annual leave per year."),
    ]
    out = reranker.rerank("How many days of annual leave do full-time employees get?", cands, top_k=2)
    assert not out.fallback_used
    assert out.results[0].chunk_id == "c2"
    assert out.results[0].rerank_score is not None


@pytest.mark.integration
@pytest.mark.postgres
def test_live_hybrid_retrieval_modes_and_rag_integration(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    (tmp_path / "sec.txt").write_text(
        "Security Policy\nFIDO2 hardware keys are mandatory for SSH-PROD-01 access.\n",
        encoding="utf-8",
    )
    (tmp_path / "hr.txt").write_text(
        "Leave Policy\nFull-time employees receive 18 days of paid annual leave.\n",
        encoding="utf-8",
    )

    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_p3_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)

        store.ingest_file(tmp_path / "sec.txt", embedder, tenant_id="p3-t1", retrieval_profile="p3-prof")
        store.ingest_file(tmp_path / "hr.txt", embedder, tenant_id="p3-t1", retrieval_profile="p3-prof")

        class _FakeCE:
            def predict(self, pairs, batch_size=16, show_progress_bar=False):
                return [5.0 if "SSH-PROD-01" in text else 0.1 for _, text in pairs]

        retriever = HybridRetriever(store, embedder, reranker=CrossEncoderReranker(model=_FakeCE()))
        for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            out = retriever.retrieve(
                "SSH-PROD-01",
                tenant_id="p3-t1",
                config=HybridRetrievalConfig(mode=mode, top_k=2, retrieval_profile="p3-prof"),  # type: ignore[arg-type]
            )
            assert len(out.results) >= 1
            assert out.diagnostics.mode == mode
            assert out.results[0].document_name == "sec.txt"

        # LangChain adapter check
        lc = LangChainRetrieverAdapter(
            retriever,
            tenant_id="p3-t1",
            config=HybridRetrievalConfig(mode="hybrid", top_k=2, retrieval_profile="p3-prof"),
        )
        docs = lc.invoke("SSH-PROD-01")
        assert docs[0]["metadata"]["document_name"] == "sec.txt"

        # End-to-end RAG integration with fake LLM
        class _FakeLLM:
            model = "fake-llama"

            def chat(self, messages, *, temperature=0.0, num_predict=512):
                return OllamaResponse(
                    text="FIDO2 hardware keys are required for SSH-PROD-01 [S1].",
                    model="fake-llama",
                    total_duration_ms=5.0,
                )

        rag_ans = run_pgvector_rag(
            "What is required for SSH-PROD-01?",
            tenant_id="p3-t1",
            embedder=embedder,
            store=store,
            llm_client=_FakeLLM(),
            top_k=2,
            retrieval_profile="p3-prof",
            retrieval_mode="hybrid_rerank",
            hybrid_retriever=retriever,
        )
        assert rag_ans.status == AnswerStatus.ANSWERED
        assert rag_ans.citations[0].document_name == "sec.txt"
        assert rag_ans.retrieval_diagnostics is not None
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()
