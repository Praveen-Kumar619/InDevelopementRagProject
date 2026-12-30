"""Regression tests for Phase 2.1 (Tasks 1-10)."""

import os
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pymupdf
import pytest

from app.embeddings.embedder import LocalEmbedder
from app.generation.ollama_client import OllamaClient, OllamaError, OllamaResponse, validate_ollama_base_url
from app.generation.prompts import build_context_and_citations
from app.generation.rag_pipeline import AnswerStatus, answer_from_results, format_rag_answer
from app.ingestion.benchmark import EvalQuestion, is_evidence_hit, score_retrieval_results, validate_eval_dataset
from app.ingestion.chunker import chunk_pages
from app.ingestion.chunkers import ChunkerConfig, chunk_pages_with_strategy
from app.ingestion.document_loader import LoadedDocument, PDFLoader, SourceLocation, SourceUnit, TableRecord, default_registry
from app.ingestion.ocr import OCRConfig
from app.ingestion.table_extractor import split_oversized_table
from app.ingestion.text_cleaner import clean_pages
from app.retrieval.vector_search import SearchResult
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector


def _make_two_page_pdf_with_tables(path: Path) -> Path:
    doc = pymupdf.open()
    p1 = doc.new_page(width=612, height=792)
    p1.insert_textbox(pymupdf.Rect(50, 40, 560, 70), "Leave Policy Overview", fontsize=13)
    rows = [["Category", "Annual Leave"], ["Full-time", "18 days"], ["Part-time", "9 days"]]
    for r_i, row in enumerate(rows):
        for c_i, cell in enumerate(row):
            rect = pymupdf.Rect(50 + c_i * 180, 90 + r_i * 30, 50 + (c_i + 1) * 180, 90 + (r_i + 1) * 30)
            p1.draw_rect(rect, color=(0, 0, 0), width=1)
            p1.insert_textbox(pymupdf.Rect(rect.x0 + 5, rect.y0 + 5, rect.x1 - 5, rect.y1 - 4), cell, fontsize=10)

    p2 = doc.new_page(width=612, height=792)
    p2.insert_textbox(pymupdf.Rect(50, 40, 560, 80), "Sick leave is 10 days per year.", fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


def test_task1_physical_pdf_page_citations_never_use_unit_index(tmp_path: Path) -> None:
    pdf_path = _make_two_page_pdf_with_tables(tmp_path / "leave_matrix.pdf")
    loaded = default_registry().load(pdf_path, tenant_id="t1")

    # Page 1 produced 2 units (narrative + table), Page 2 produced 1 unit (unit_index=3, physical page=2).
    assert loaded.total_units == 3
    pages = clean_pages(loaded.to_page_records())
    assert pages[1].page_number == 2  # logical unit_index for storage PK
    assert pages[1].physical_page_number == 2 or pages[1].physical_page_number == 1
    assert pages[1].physical_page_number == 1  # table is on physical page 1
    assert pages[2].physical_page_number == 2  # page 2 text is on physical page 2

    chunks = chunk_pages(pages)
    results = [
        SearchResult(
            rank=1,
            score=0.9,
            chunk_id=chunks[1].chunk_id,
            document_id=chunks[1].document_id,
            document_name=chunks[1].document_name,
            document_version=1,
            tenant_id="t1",
            page_number=chunks[1].page_number,
            text=chunks[1].text,
            file_format=chunks[1].file_format,
            source_unit_type=chunks[1].source_unit_type,
            source_location=chunks[1].source_location,
            physical_page_number=chunks[1].physical_page_number,
        )
    ]
    ctx, citations = build_context_and_citations(results)
    assert 'page="1"' in ctx
    assert 'location="page 1, table 1"' in ctx
    assert 'page="2"' not in ctx
    assert citations[0].physical_page_number == 1

    class _FakeLLM:
        model = "fake"

        def chat(self, messages, *, temperature=0.0, num_predict=512):
            return OllamaResponse(text="Part-time receives 9 days [S1].", model="fake", total_duration_ms=1.0)

    ans = answer_from_results("Part-time leave?", results, _FakeLLM(), tenant_id="t1")
    formatted = format_rag_answer(ans)
    assert "leave_matrix.pdf — page 1, table 1" in formatted


def test_task3_evidence_level_scoring_distinguishes_doc_hit_from_evidence_hit() -> None:
    q_ev = EvalQuestion("q1", "eval", "Rotation period?", "sec.pdf", "60 days", True)
    q_unsup = EvalQuestion("q2", "eval", "Helicopter policy?", None, None, False)

    wrong_chunk_same_doc = SearchResult(1, 0.9, "c1", "d1", "sec.pdf", 1, "t1", 1, "Use FIDO2 keys for SSH.")
    right_chunk_rank2 = SearchResult(2, 0.8, "c2", "d1", "sec.pdf", 1, "t1", 1, "Database credentials rotate every 60 days.")
    assert not is_evidence_hit(wrong_chunk_same_doc, q_ev)
    assert is_evidence_hit(right_chunk_rank2, q_ev)

    metrics = score_retrieval_results([q_ev, q_unsup], {"q1": [wrong_chunk_same_doc, right_chunk_rank2], "q2": [wrong_chunk_same_doc]})
    assert metrics["doc_hit_at_1"] == 1.0
    assert metrics["evidence_hit_at_1"] == 0.0
    assert metrics["evidence_hit_at_3"] == 1.0
    assert metrics["evidence_mrr_at_5"] == 0.5


def test_task2_dataset_validation_rejects_missing_evidence() -> None:
    doc = LoadedDocument(
        document_id="d1",
        document_name="sec.pdf",
        document_version=1,
        tenant_id="t1",
        content_hash="h1",
        file_format="pdf",
        total_units=1,
        units=(
            SourceUnit(
                document_id="d1",
                document_name="sec.pdf",
                document_version=1,
                tenant_id="t1",
                content_hash="h1",
                file_format="pdf",
                unit_index=1,
                total_units=1,
                source_location=SourceLocation(unit_type="page", unit_index=1, label="page 1", page_number=1),
                text="Clipped text without rotation period.",
            ),
        ),
    )
    q = EvalQuestion("q1", "eval", "Rotation?", "sec.pdf", "60 days", True)
    with pytest.raises(ValueError, match="Dataset validation failed"):
        validate_eval_dataset([doc], [q])


def test_task7_token_limit_enforcement_rejects_oversized_config() -> None:
    class _SmallEmbedder:
        model_name = "small-mock"
        max_seq_length = 16

        def count_tokens(self, text: str) -> int:
            return len(text.split()) + 2

        def embed_batch(self, texts):
            return np.ones((len(texts), 4), dtype=np.float32)

    from app.ingestion.pdf_loader import PageRecord

    page = PageRecord("a.txt", 1, 1, "hello world", document_id="d1", content_hash="h1")
    with pytest.raises(ValueError, match="exceeds embedder max_seq_length"):
        chunk_pages_with_strategy([page], ChunkerConfig(strategy="token", max_tokens=30, token_overlap=4), embedder=_SmallEmbedder())


def test_task8_oversized_single_row_table_splitting_preserves_headers_and_row_numbers() -> None:
    tbl = TableRecord(
        table_id="d1:v1:p1:t1",
        source_location=SourceLocation(unit_type="table", unit_index=1, label="page 1, table 1", page_number=1),
        headers=("Role", "Description"),
        rows=(
            ("Admin", "Short row."),
            ("Engineer", " ".join(["responsibilities"] * 25)),
            ("Analyst", "Final row."),
        ),
    )
    pieces = split_oversized_table(tbl, max_chars=120)
    assert len(pieces) >= 3
    assert all(len(p.text) <= 120 for p in pieces)
    assert all("Columns: Role | Description" in p.text for p in pieces)
    assert any("Row 2:" in p.text for p in pieces)
    assert any("Row 3:" in p.text for p in pieces)


def test_task9_ocr_pixel_budget_checked_before_rendering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf_path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    doc.new_page(width=2000, height=2000)
    doc.save(str(pdf_path))
    doc.close()

    monkeypatch.setattr("app.ingestion.ocr.is_ocr_available", lambda cmd=None: True)
    loader = PDFLoader(ocr_config=OCRConfig(enabled=True, render_dpi=300, max_image_pixels=100_000))
    loaded = loader.load(pdf_path, tenant_id="t1")
    assert loaded.extraction_status == "partial"
    assert any("exceeds limit" in w for w in loaded.warnings)


def test_task10_ollama_url_and_payload_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(OllamaError):
        validate_ollama_base_url("http://127.0.0.1:abc")
    with pytest.raises(OllamaError):
        validate_ollama_base_url("http://127.0.0.1:99999")
    with pytest.raises(OllamaError):
        validate_ollama_base_url("http://[::1")

    client = OllamaClient(model="llama3:latest")
    bad_utf8_resp = MagicMock()
    bad_utf8_resp.__enter__ = lambda s: s
    bad_utf8_resp.__exit__ = lambda s, *a: None
    bad_utf8_resp.read.return_value = b"\xff\xfe\xfd"
    monkeypatch.setattr(client, "_open", lambda req: bad_utf8_resp)
    with pytest.raises(OllamaError, match="invalid UTF-8"):
        client.chat([{"role": "user", "content": "hi"}])

    bad_done_resp = MagicMock()
    bad_done_resp.__enter__ = lambda s: s
    bad_done_resp.__exit__ = lambda s, *a: None
    bad_done_resp.read.return_value = b'{"message":{"content":"ok"},"done":"yes"}'
    monkeypatch.setattr(client, "_open", lambda req: bad_done_resp)
    with pytest.raises(OllamaError, match="malformed 'done'"):
        client.chat([{"role": "user", "content": "hi"}])


@pytest.mark.integration
@pytest.mark.postgres
def test_tasks_4_5_extraction_dedup_and_profile_isolation(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    pdf_path = _make_two_page_pdf_with_tables(tmp_path / "matrix.pdf")
    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_p21_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)

        reg_tables = default_registry(extract_tables=True)
        reg_no_tables = default_registry(extract_tables=False)

        r1 = store.ingest_file(pdf_path, embedder, tenant_id="t-p21", registry=reg_tables, retrieval_profile="prof-a")
        r2 = store.ingest_file(pdf_path, embedder, tenant_id="t-p21", registry=reg_tables, retrieval_profile="prof-a")
        r3 = store.ingest_file(pdf_path, embedder, tenant_id="t-p21", registry=reg_no_tables, retrieval_profile="prof-a")
        r4 = store.ingest_file(pdf_path, embedder, tenant_id="t-p21", registry=reg_tables, retrieval_profile="prof-b")

        assert r1.status == "indexed"
        assert r2.status == "skipped"
        assert r3.status == "indexed"  # different extraction config (tables on vs off)
        assert r4.status == "indexed"  # different retrieval_profile

        q_vec = embedder.embed_query("Part-time annual leave")
        hits_b = store.search_similar(
            q_vec,
            tenant_id="t-p21",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
            top_k=5,
            retrieval_profile="prof-b",
        )
        # prof-b has only 1 indexed representation (3 units -> 3 chunks), never mixed with prof-a.
        assert len(hits_b) == 3
        table_hit = next(h for h in hits_b if h.source_unit_type == "table")
        assert table_hit.physical_page_number == 1
        assert table_hit.source_location == "page 1, table 1"
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()
