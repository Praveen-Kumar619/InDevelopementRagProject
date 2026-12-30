"""Regression tests for Phase 4.1 (grounding, sufficiency, coverage, budgets, revisions, E2E)."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.agentic.benchmark_phase4_1 import SourceBoundRequirement, score_source_bound_evidence
from app.agentic.config import AgenticConfig
from app.agentic.service import AgenticRAGService, _checkpoint_key
from app.agentic.state import VerificationStatus, WorkflowStatus
from app.agentic.validation import (
    deterministic_validate_answer,
    heuristic_grade_candidates,
    recompute_coverage_from_evidence,
)
from app.embeddings.embedder import LocalEmbedder
from app.generation.langchain_ollama import LocalOllamaChatModel
from app.generation.ollama_client import OllamaClient, OllamaError, OllamaResponse
from app.generation.prompts import Citation
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_search import SearchResult
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, TenantIsolationError, connect_pgvector


def _sr(
    cid: str,
    text: str,
    *,
    doc_name: str = "policy.txt",
    tenant_id: str = "t1",
    profile: str = "p1",
    rank: int = 1,
    score: float = 0.9,
) -> SearchResult:
    return SearchResult(
        rank=rank,
        score=score,
        chunk_id=cid,
        document_id=f"doc-{cid}",
        document_name=doc_name,
        document_version=1,
        tenant_id=tenant_id,
        page_number=1,
        physical_page_number=None,
        source_location="line 1",
        text=text,
        retrieval_method="hybrid",
        retrieval_profile=profile,
    )


def _cit(cid: str = "c1", label: str = "S1") -> Citation:
    return Citation(
        label=label,
        document_name="policy.txt",
        document_id=f"doc-{cid}",
        document_version=1,
        tenant_id="t1",
        page_number=1,
        chunk_id=cid,
        score=0.9,
        file_format="txt",
        source_location="line 1",
    )


class _ScriptedLLM:
    def __init__(self, responses: list[str | Exception], model: str = "fake-ollama") -> None:
        self.model = model
        self._responses = list(responses)
        self.calls = 0
        self.timeout_seconds = 30.0

    def chat(self, messages, *, temperature=0.0, num_predict=512) -> OllamaResponse:
        self.calls += 1
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call!")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return OllamaResponse(text=item, model=self.model, total_duration_ms=1.0)


# ---------------------------------------------------------------------------
# Milestone 1 — Source-bound multi-evidence scoring
# ---------------------------------------------------------------------------

def test_m1_source_bound_evidence_rejects_wrong_document_substring() -> None:
    cands = [
        _sr("c1", "The policy mentions RPO-60S in a footnote.", doc_name="wrong_doc.txt"),
        _sr("c2", "Failover restores service within RTO-20M.", doc_name="06_dr_plan_rto.txt"),
    ]
    reqs = (
        SourceBoundRequirement("R1", "05_dr_plan_rpo.txt", "RPO-60S"),
        SourceBoundRequirement("R2", "06_dr_plan_rto.txt", "RTO-20M"),
    )
    full, partial, recall = score_source_bound_evidence(cands, reqs)
    assert full is False
    assert partial is True
    assert recall == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Milestone 2 — Fail-closed semantic grounding validation
# ---------------------------------------------------------------------------

def test_m2_deterministic_validator_never_marks_semantic_grounding_verified() -> None:
    val, used, unk = deterministic_validate_answer(
        "Full-time employees receive 999 days of annual leave [S1].",
        [_cit("c1", "S1")],
    )
    assert val["citation_syntax_ok"] is True
    assert val["grounding_ok"] is False
    assert val["verification_status"] == VerificationStatus.UNVERIFIED.value
    assert len(used) == 1 and unk == []


def test_m2_fail_closed_when_grounding_verifier_errors_or_disabled() -> None:
    retriever = MagicMock(spec=HybridRetriever)
    retriever.retrieve.return_value = MagicMock(
        results=(_sr("c1", "Full-time employees receive 18 days annual leave per year."),),
        diagnostics=MagicMock(cache_hit=True, corpus_revision=1),
    )

    # Case 1: Verifier returns malformed JSON -> MUST NOT return ANSWERED!
    llm_bad_ver = _ScriptedLLM(
        [
            "Full-time employees receive 999 days annual leave [S1].",
            "NOT VALID JSON AT ALL",
        ]
    )
    cfg_ver = AgenticConfig(
        routing_policy="heuristic",
        retrieval_profile="p1",
        enable_llm_evidence_grading=False,
        enable_llm_grounding_check=True,
        max_retrieval_rounds=1,
    )
    res_err = AgenticRAGService(retriever, LocalOllamaChatModel(client=llm_bad_ver), cfg_ver).ask(
        "How many annual leave days do full-time employees receive?",
        tenant_id="t1",
        retrieval_profile="p1",
    )
    assert res_err.status == WorkflowStatus.UNVERIFIED
    assert res_err.verification_status == VerificationStatus.VERIFICATION_ERROR
    assert res_err.answer == ""

    # Case 2: Grounding explicitly disabled -> status clearly reports DISABLED!
    llm_dis = _ScriptedLLM(["Full-time employees receive 18 days annual leave [S1]."])
    cfg_dis = AgenticConfig(
        routing_policy="heuristic",
        retrieval_profile="p1",
        enable_llm_evidence_grading=False,
        enable_llm_grounding_check=False,
        max_retrieval_rounds=1,
    )
    res_dis = AgenticRAGService(retriever, LocalOllamaChatModel(client=llm_dis), cfg_dis).ask(
        "How many annual leave days do full-time employees receive?",
        tenant_id="t1",
        retrieval_profile="p1",
    )
    assert res_dis.status == WorkflowStatus.ANSWERED
    assert res_dis.verification_status == VerificationStatus.DISABLED


# ---------------------------------------------------------------------------
# Milestone 3 — Topical relevance vs. sufficiency
# ---------------------------------------------------------------------------

def test_m3_topical_chunk_without_number_is_not_sufficient() -> None:
    cands = [
        _sr(
            "c1",
            "Full-time employees receive annual leave days according to company policy. No specific entitlement is listed.",
        )
    ]
    graded, suff, cov, missing, _ = heuristic_grade_candidates(
        "How many annual leave days do full-time employees receive?",
        ["How many annual leave days do full-time employees receive?"],
        cands,
    )
    assert graded[0]["label"] == "partially_relevant"
    assert suff == "insufficient"
    assert len(missing) == 1


# ---------------------------------------------------------------------------
# Milestone 4 — Rewritten queries executed & coverage recomputed on pruning
# ---------------------------------------------------------------------------

def test_m4_rewritten_query_reaches_retriever_and_coverage_recomputed() -> None:
    seen_queries: list[str] = []

    def _ret(query, *, tenant_id, config):
        seen_queries.append(query)
        if "annual leave" in query.lower():
            res = (_sr("c_ok", "Full-time employees receive 18 days of annual leave entitlement."),)
        else:
            res = (_sr("c_weak", "General handbook introduction."),)
        return MagicMock(results=res, diagnostics=MagicMock(cache_hit=True, corpus_revision=1))

    retriever = MagicMock(spec=HybridRetriever)
    retriever.retrieve.side_effect = _ret
    retriever.get_reranker.return_value = CrossEncoderReranker(
        model=MagicMock(predict=lambda pairs, **kw: [1.0 for _ in pairs])
    )
    llm = _ScriptedLLM(
        [
            "Full-time employees receive 18 days of annual leave [S1].",
            json.dumps(
                {
                    "supported": True,
                    "addresses_question": True,
                    "subquestions_covered": True,
                    "unsupported_claims": False,
                    "contradicted": False,
                    "claim_checks": [
                        {
                            "claim": "18 days annual leave",
                            "citations": ["S1"],
                            "supported": True,
                            "evidence_ref": "S1",
                            "contradiction": False,
                        }
                    ],
                    "reason": "Exact match in S1.",
                }
            ),
        ]
    )
    cfg = AgenticConfig(
        routing_policy="heuristic",
        retrieval_profile="p1",
        enable_llm_evidence_grading=False,
        enable_llm_grounding_check=True,
        max_retrieval_rounds=2,
    )
    res = AgenticRAGService(retriever, LocalOllamaChatModel(client=llm), cfg).ask(
        "How many vacation days do full-time employees get?",
        tenant_id="t1",
        retrieval_profile="p1",
    )
    assert any("annual leave" in q.lower() for q in seen_queries)
    assert res.status == WorkflowStatus.ANSWERED
    assert res.verification_status == VerificationStatus.VERIFIED
    assert res.cited_chunk_ids == ("c_ok",)

    # Recompute coverage returns False when supporting chunk is pruned out.
    reqs = [{"req_id": "R1", "text": "How many annual leave days?", "is_original": True}]
    cov, missing = recompute_coverage_from_evidence(reqs, [])  # type: ignore[arg-type]
    assert cov == {"R1": False} and len(missing) == 1


# ---------------------------------------------------------------------------
# Milestone 5 — Corpus revision retry exhaustion, budgets, checkpoint keys
# ---------------------------------------------------------------------------

def test_m5_corpus_revision_retry_exhaustion_and_checkpoint_collision_safety() -> None:
    rev = 0

    def _shifting_rev(query, *, tenant_id, config):
        nonlocal rev
        rev += 1
        return MagicMock(
            results=(_sr(f"c{rev}", f"Annual leave is 18 days (rev {rev})."),),
            diagnostics=MagicMock(cache_hit=False, corpus_revision=rev),
        )

    retriever = MagicMock(spec=HybridRetriever)
    retriever.retrieve.side_effect = _shifting_rev
    llm = _ScriptedLLM([])  # Must never call LLM after revision conflict!
    cfg = AgenticConfig(
        routing_policy="heuristic",
        retrieval_profile="p1",
        enable_llm_evidence_grading=False,
        max_corpus_revision_retries=0,
        max_retrieval_rounds=1,
    )
    res = AgenticRAGService(retriever, LocalOllamaChatModel(client=llm), cfg).ask(
        "What are the RPO and RTO targets?",
        tenant_id="t1",
        retrieval_profile="p1",
    )
    assert res.status == WorkflowStatus.BUDGET_EXHAUSTED
    assert llm.calls == 0

    # Ambiguous colon-containing tenant/thread IDs produce distinct SHA-256 keys.
    assert _checkpoint_key("a:b", "p", "c") != _checkpoint_key("a", "b:p", "c")


# ---------------------------------------------------------------------------
# Milestone 8 — Real local Ollama end-to-end WITH semantic grounding enabled
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.postgres
@pytest.mark.ollama
def test_live_e2e_phase4_1_with_real_llm_grounding_enabled(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set.")

    ollama = OllamaClient(num_gpu=0 if os.environ.get("OLLAMA_CPU") == "1" else None)
    if not ollama.is_available():
        pytest.skip("Local Ollama server not running.")

    doc = tmp_path / "sla.txt"
    doc.write_text(
        "Incident SLA Policy\nSEV-1 critical outages require acknowledgment within 15 minutes.\n",
        encoding="utf-8",
    )

    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_p41e2e_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)
        store.ingest_file(doc, embedder, tenant_id="p41-t1", retrieval_profile="p41-prof")

        retriever = HybridRetriever(store, embedder)
        cfg = AgenticConfig(
            routing_policy="heuristic",
            retrieval_profile="p41-prof",
            enable_llm_evidence_grading=False,
            enable_llm_grounding_check=True,
            max_retrieval_rounds=2,
            max_model_calls=6,
        )
        res = AgenticRAGService(retriever, LocalOllamaChatModel(client=ollama), cfg).ask(
            "What is the acknowledgment SLA for SEV-1 outages?",
            tenant_id="p41-t1",
            retrieval_profile="p41-prof",
        )
        # Either verified end-to-end OR explicitly failed closed as unverified (never silently fake-verified!).
        assert res.verification_status in (
            VerificationStatus.VERIFIED,
            VerificationStatus.UNVERIFIED,
            VerificationStatus.VERIFICATION_ERROR,
        )
        assert len(res.generation_context_evidence) >= 1
        assert res.corpus_revision is not None
        if res.status == WorkflowStatus.ANSWERED:
            assert res.verification_status == VerificationStatus.VERIFIED
            assert "15" in res.answer
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()

