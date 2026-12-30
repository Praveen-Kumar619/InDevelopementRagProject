"""Comprehensive unit and live integration tests for Phase 4 (LangChain + LangGraph)."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from langchain_core.documents import Document

from app.agentic.config import AgenticConfig
from app.agentic.routing import (
    classify_query_heuristic,
    deterministic_rewrite_fallback,
    merge_multi_query_evidence,
    select_retrieval_mode,
    should_conditionally_rerank,
)
from app.agentic.service import AgenticRAGService, format_agentic_result
from app.agentic.state import WorkflowStatus
from app.agentic.validation import deterministic_validate_answer, heuristic_grade_candidates
from app.embeddings.embedder import LocalEmbedder
from app.generation.langchain_ollama import LocalOllamaChatModel, extract_json_object
from app.generation.ollama_client import OllamaClient, OllamaError, OllamaResponse
from app.generation.prompts import Citation
from app.retrieval.bm25_search import BM25ChunkRecord, BM25IndexManager
from app.retrieval.hybrid_retriever import HybridRetrievalConfig, HybridRetriever
from app.retrieval.langchain_adapter import (
    EnterpriseLangChainRetriever,
    document_to_search_result,
    documents_to_search_results,
    search_result_to_document,
)
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.scope import validate_candidate_scope
from app.retrieval.vector_search import SearchResult
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, TenantIsolationError, connect_pgvector


def _sr(
    cid: str,
    text: str,
    *,
    tenant_id: str = "t1",
    profile: str = "p1",
    doc_id: str | None = None,
    doc_name: str = "policy.pdf",
    phys_page: int = 1,
    score: float = 0.9,
    rank: int = 1,
    method: str = "hybrid",
) -> SearchResult:
    return SearchResult(
        rank=rank,
        score=score,
        chunk_id=cid,
        document_id=doc_id or f"doc-{cid}",
        document_name=doc_name,
        document_version=1,
        tenant_id=tenant_id,
        page_number=phys_page,
        physical_page_number=phys_page,
        source_location=f"page {phys_page}",
        text=text,
        retrieval_method=method,
        retrieval_profile=profile,
    )


class _FakeLLM:
    def __init__(self, responses: list[str | Exception], model: str = "fake-llama") -> None:
        self.model = model
        self._responses = list(responses)
        self.calls = 0

    def chat(self, messages, *, temperature=0.0, num_predict=512) -> OllamaResponse:
        self.calls += 1
        if not self._responses:
            return OllamaResponse(text="Insufficient evidence in the provided documents.", model=self.model, total_duration_ms=1.0)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return OllamaResponse(text=item, model=self.model, total_duration_ms=2.0)


class _FakeEmbedder:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model_revision = "rev-test"
    offline_mode = True

    def embed_query(self, query: str) -> np.ndarray:
        return np.ones(384, dtype=np.float32) / np.sqrt(384)


# ---------------------------------------------------------------------------
# Milestone 1 — DB namespace cache isolation & candidate scope validation
# ---------------------------------------------------------------------------

def test_m1_different_db_namespaces_do_not_share_bm25_cache_with_same_revision() -> None:
    mgr = BM25IndexManager()

    class _NamespacedStore:
        def __init__(self, ns: str, text: str) -> None:
            self._ns = ns
            self._text = text

        def get_corpus_namespace(self) -> str:
            return self._ns

        def get_corpus_revision(self, *, tenant_id: str, retrieval_profile: str = "default") -> int:
            return 5  # Identical revision across different DBs!

        def load_bm25_snapshot(self, *, tenant_id: str, retrieval_profile: str = "default", **kwargs):
            return 5, [
                BM25ChunkRecord(
                    chunk_id="c1",
                    document_id="d1",
                    document_name="doc.txt",
                    document_version=1,
                    tenant_id=tenant_id,
                    page_number=1,
                    text=self._text,
                    retrieval_profile=retrieval_profile,
                )
            ]

    s1 = _NamespacedStore("ns-db-alpha", "ZEPPELIN-ALPHA")
    s2 = _NamespacedStore("ns-db-beta", "SUBMARINE-BETA")

    idx1, hit1 = mgr.get_or_build_with_status(s1, tenant_id="t1", retrieval_profile="p1")
    idx2, hit2 = mgr.get_or_build_with_status(s2, tenant_id="t1", retrieval_profile="p1")
    assert not hit1 and not hit2
    assert idx1 is not idx2
    assert len(idx1.search("ZEPPELIN-ALPHA")) == 1
    assert idx2.search("ZEPPELIN-ALPHA") == []
    assert len(idx2.search("SUBMARINE-BETA")) == 1


def test_m1_validate_candidate_scope_blocks_out_of_scope_and_conflicts() -> None:
    with pytest.raises(TenantIsolationError, match="tenant"):
        validate_candidate_scope([_sr("c1", "x", tenant_id="t2")], tenant_id="t1", retrieval_profile="p1")
    with pytest.raises(TenantIsolationError, match="retrieval_profile"):
        validate_candidate_scope([_sr("c1", "x", profile="p2")], tenant_id="t1", retrieval_profile="p1")
    with pytest.raises(TenantIsolationError, match="conflicting identity"):
        validate_candidate_scope(
            [_sr("c1", "x", doc_id="d1"), _sr("c1", "x", doc_id="d2")],
            tenant_id="t1",
            retrieval_profile="p1",
        )


# ---------------------------------------------------------------------------
# Milestone 2 — Genuine LangChain Document, BaseRetriever & ChatModel
# ---------------------------------------------------------------------------

def test_m2_langchain_document_roundtrip_and_base_retriever() -> None:
    orig = _sr("c1", "Full-time employees receive 18 days annual leave.", doc_name="hr.pdf", phys_page=2)
    doc = search_result_to_document(orig)
    assert isinstance(doc, Document)
    assert doc.page_content == orig.text
    assert doc.metadata["physical_page_number"] == 2
    assert doc.metadata["tenant_id"] == "t1"

    restored = document_to_search_result(doc)
    assert restored.chunk_id == orig.chunk_id
    assert restored.document_name == "hr.pdf"
    assert restored.physical_page_number == 2

    with pytest.raises(TenantIsolationError):
        documents_to_search_results([doc], tenant_id="other-tenant", retrieval_profile="p1")

    retriever = MagicMock(spec=HybridRetriever)
    retriever.retrieve.return_value = MagicMock(results=(orig,))
    lc_ret = EnterpriseLangChainRetriever(
        retriever=retriever,
        tenant_id="t1",
        config=HybridRetrievalConfig(mode="hybrid", top_k=3, retrieval_profile="p1"),
    )
    docs = lc_ret.invoke("annual leave")
    assert len(docs) == 1
    assert isinstance(docs[0], Document)
    assert docs[0].metadata["chunk_id"] == "c1"


def test_m2_langchain_ollama_chat_model_preserves_metadata_and_errors() -> None:
    fake = _FakeLLM(["Hello world"])
    chat = LocalOllamaChatModel(client=fake)
    from langchain_core.messages import HumanMessage

    ai_msg = chat.invoke([HumanMessage(content="hi")])
    assert ai_msg.content == "Hello world"
    assert ai_msg.response_metadata["model"] == "fake-llama"
    assert ai_msg.response_metadata["truncated"] is False

    broken = LocalOllamaChatModel(client=_FakeLLM([OllamaError("offline")]))
    with pytest.raises(OllamaError):
        broken.invoke([HumanMessage(content="hi")])

    assert extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}


# ---------------------------------------------------------------------------
# Milestones 3–7 — Routing, Rewriting, Grading, Validation & Full Graph
# ---------------------------------------------------------------------------

def test_m4_m5_routing_rewriting_and_multi_query_merge() -> None:
    cat, comp, sqs = classify_query_heuristic("What does ERR-PGV-409 mean?")
    assert cat == "exact_identifier" and comp == "simple" and len(sqs) == 1

    cat2, comp2, sqs2 = classify_query_heuristic("What are the RPO and RTO targets?")
    assert cat2 in ("multi_part", "semantic_factual")
    if cat2 == "multi_part":
        assert len(sqs2) >= 2

    cfg = AgenticConfig(routing_policy="heuristic")
    mode, _, _ = select_retrieval_mode("exact_identifier", cfg)
    assert mode == "bm25"

    rw = deterministic_rewrite_fallback("How many vacation days?", attempted_queries=["How many vacation days?"])
    assert rw is not None and "annual leave" in rw.lower()

    # Follow-up rewrite uses conversation context
    rw_fu = deterministic_rewrite_fallback(
        "What about part-time?",
        attempted_queries=["What about part-time?"],
        conversation_history=[{"role": "user", "content": "How many annual leave days for full-time?"}],
    )
    assert rw_fu is not None and "annual leave" in rw_fu.lower()

    # Conditional reranking skips single candidate
    assert should_conditionally_rerank([_sr("c1", "x")], category="semantic_factual", config=cfg)[0] is False

    merged, sources = merge_multi_query_evidence(
        [],
        [
            ("q1", [_sr("c1", "a", rank=1), _sr("c2", "b", rank=2)]),
            ("q2", [_sr("c2", "b", rank=1), _sr("c3", "c", rank=2)]),
        ],
        max_candidates=2,
    )
    assert len(merged) == 2
    assert merged[0].chunk_id == "c2"  # appeared in both q1 and q2
    assert set(sources["c2"]) == {"q1", "q2"}


def test_m6_m7_grading_and_citation_validation() -> None:
    cands = [_sr("c1", "Full-time employees receive 18 days annual leave per year.")]
    graded, suff, cov, missing, _ = heuristic_grade_candidates(
        "How many annual leave days do full-time employees receive?",
        ["How many annual leave days do full-time employees receive?"],
        cands,
    )
    assert suff == "sufficient"
    assert graded[0]["label"] == "directly_relevant"
    assert missing == []

    cit = Citation(
        label="S1",
        document_name="policy.pdf",
        document_id="d1",
        document_version=1,
        tenant_id="t1",
        page_number=1,
        chunk_id="c1",
        score=0.9,
        physical_page_number=1,
        source_location="page 1",
    )
    val_bad, _, unk = deterministic_validate_answer("18 days [S99].", [cit])
    assert not val_bad["passed"] and "S99" in unk

    val_ok, used, _ = deterministic_validate_answer("Employees get 18 days annual leave [S1].", [cit])
    assert val_ok["passed"] and len(used) == 1


def test_m3_m8_langgraph_corrective_retry_regen_abstention_and_checkpoint_isolation() -> None:
    # First retrieval returns weak/irrelevant chunk; second returns relevant answer chunk.
    call_count = 0

    def _fake_retrieve(query, *, tenant_id, config):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            res = (_sr("c_irrel", "Office plants are watered on Tuesdays.", tenant_id=tenant_id, profile=config.retrieval_profile),)
        else:
            res = (_sr("c_good", "Full-time employees receive 18 days of annual leave entitlement.", tenant_id=tenant_id, profile=config.retrieval_profile),)
        return MagicMock(
            results=res,
            diagnostics=MagicMock(cache_hit=True, corpus_revision=1),
        )

    retriever = MagicMock(spec=HybridRetriever)
    retriever.retrieve.side_effect = _fake_retrieve
    retriever.get_reranker.return_value = CrossEncoderReranker(
        model=MagicMock(predict=lambda pairs, **kw: [1.0 for _ in pairs])
    )

    # First generation draft omits citation -> validator triggers regeneration -> second draft succeeds!
    llm = _FakeLLM(
        [
            "Full-time employees receive 18 days annual leave.",  # missing [S1]
            "Full-time employees receive 18 days annual leave [S1].",  # valid!
        ]
    )
    cfg = AgenticConfig(
        routing_policy="heuristic",
        retrieval_profile="p1",
        enable_llm_evidence_grading=False,
        enable_llm_grounding_check=False,
        max_retrieval_rounds=2,
        max_generation_attempts=2,
    )
    service = AgenticRAGService(retriever, LocalOllamaChatModel(client=llm), cfg)

    res = service.ask(
        "How many vacation days do full-time employees receive?",
        tenant_id="t1",
        retrieval_profile="p1",
        thread_id="session-1",
    )
    assert res.status == WorkflowStatus.ANSWERED
    assert res.retrieval_attempts == 2
    assert res.rewrite_attempts >= 1
    assert res.generation_attempts == 2
    assert res.validation_attempts == 2
    assert len(res.citations) == 1
    assert "Execution Trace:" in format_agentic_result(res, show_trace=True)

    # Cross-tenant access to same checkpoint thread MUST fail closed!
    with pytest.raises(TenantIsolationError, match="ownership mismatch"):
        service.ask("Follow up?", tenant_id="t2", retrieval_profile="p1", thread_id="session-1")


@pytest.mark.integration
@pytest.mark.postgres
@pytest.mark.ollama
def test_live_e2e_postgres_langgraph_ollama_agentic_rag(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL + Ollama test.")

    doc_path = tmp_path / "leave.txt"
    doc_path.write_text(
        "Leave Policy 2026\nFull-time employees receive 18 days of paid annual leave per year.\n",
        encoding="utf-8",
    )
    ollama = OllamaClient(num_gpu=0 if os.environ.get("OLLAMA_CPU") == "1" else None)
    if not ollama.is_available():
        pytest.skip("Local Ollama server not running.")

    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_p4e2e_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)
        store.ingest_file(doc_path, embedder, tenant_id="p4-t1", retrieval_profile="p4-prof")

        retriever = HybridRetriever(store, embedder)
        chat_model = LocalOllamaChatModel(client=ollama)
        cfg = AgenticConfig(
            routing_policy="heuristic",
            retrieval_profile="p4-prof",
            enable_llm_grounding_check=False,
            max_retrieval_rounds=2,
        )
        service = AgenticRAGService(retriever, chat_model, cfg)
        res = service.ask(
            "How many annual leave days do full-time employees receive?",
            tenant_id="p4-t1",
            retrieval_profile="p4-prof",
            thread_id="live-e2e-1",
        )
        assert res.status in (WorkflowStatus.ANSWERED, WorkflowStatus.PARTIAL_ANSWER)
        assert "18" in res.answer
        assert len(res.citations) >= 1
        assert res.citations[0].document_name == "leave.txt"
        assert res.corpus_revision is not None
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()

