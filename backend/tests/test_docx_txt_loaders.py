"""Unit and integration tests for Milestone 9 DOCX and TXT ingestion."""

import os
import uuid
import zipfile
from pathlib import Path

import pytest
from docx import Document

from app.embeddings.embedder import LocalEmbedder
from app.generation.prompts import build_context_and_citations
from app.ingestion.chunker import chunk_pages
from app.ingestion.document_loader import (
    DocumentLoadError,
    EmptyDocumentError,
    FileSizeLimitError,
    UnsupportedFormatError,
    default_registry,
)
from app.ingestion.docx_loader import DOCXLoader
from app.ingestion.text_cleaner import clean_pages
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector


def _make_sample_docx(path: Path) -> Path:
    doc = Document()
    doc.add_heading("Travel Expenses", level=1)
    doc.add_paragraph("Employees must submit travel claims within 30 days.")
    doc.add_paragraph("Keep original receipts for all hotel and rail bookings.")
    doc.add_paragraph("Meals above 50 EUR require manager sign-off.", style="List Bullet")

    table = doc.add_table(rows=3, cols=2)
    table.cell(0, 0).text = "Expense Category"
    table.cell(0, 1).text = "Daily Limit"
    table.cell(1, 0).text = "Meals"
    table.cell(1, 1).text = "60 EUR"
    table.cell(2, 0).text = "Hotel"
    table.cell(2, 1).text = "180 EUR"

    doc.add_heading("Approval Hierarchy", level=1)
    doc.add_paragraph("Claims exceeding 1000 EUR require Finance head approval — café & résumé rules apply.")
    doc.save(str(path))
    return path


def test_txt_loader_utf8_bom_unicode_and_line_ranges(tmp_path: Path) -> None:
    txt_path = tmp_path / "incident_procedure.txt"
    content = (
        "\ufeffIncident Response Guide\n"
        "Acknowledge P1 alerts within 15 minutes.\n"
        "\n"
        "Post-Incident Review\n"
        "Complete blameless review within 5 working days — café & naïve checks.\n"
    )
    txt_path.write_bytes(content.encode("utf-8"))

    registry = default_registry()
    loaded = registry.load(txt_path, tenant_id="tenant-txt")

    assert loaded.file_format == "txt"
    assert loaded.total_units == 2
    assert loaded.units[0].source_location.unit_type == "line_range"
    assert loaded.units[0].source_location.label == "lines 1-2"
    assert loaded.units[1].source_location.label == "lines 4-5"
    assert "café" in loaded.units[1].text


def test_txt_loader_rejects_empty_and_invalid_encoding(tmp_path: Path) -> None:
    registry = default_registry()

    ws_file = tmp_path / "blank.txt"
    ws_file.write_text("   \n\n  \t  ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        registry.load(ws_file)

    bad_enc = tmp_path / "latin1_invalid.txt"
    bad_enc.write_bytes(b"\xff\xfe\x80\x81")
    with pytest.raises(DocumentLoadError, match="Failed to decode"):
        registry.load(bad_enc)


def test_docx_loader_preserves_order_headings_lists_and_tables(tmp_path: Path) -> None:
    docx_path = _make_sample_docx(tmp_path / "expense_policy.docx")
    registry = default_registry()
    loaded = registry.load(docx_path, tenant_id="tenant-docx")

    assert loaded.file_format == "docx"
    assert loaded.total_units == 3  # Travel Expenses paras -> Table 1 -> Approval Hierarchy para
    assert loaded.units[0].source_location.unit_type == "paragraph"
    assert loaded.units[0].section_title == "Travel Expenses"
    assert "Travel Expenses, paragraphs" in loaded.units[0].source_location.label
    assert "- Meals above 50 EUR" in loaded.units[0].text

    # Table is preserved in exact document order between the two text sections.
    assert loaded.units[1].source_location.unit_type == "table"
    assert "Travel Expenses, table 1" in loaded.units[1].source_location.label
    assert "Meals" in loaded.units[1].text
    assert "60 EUR" in loaded.units[1].text

    assert loaded.units[2].section_title == "Approval Hierarchy"
    assert "Finance head approval" in loaded.units[2].text


def test_docx_loader_rejects_legacy_doc_corrupt_empty_and_bomb(tmp_path: Path) -> None:
    registry = default_registry()

    legacy_doc = tmp_path / "legacy.doc"
    legacy_doc.write_bytes(b"dummy")
    with pytest.raises(UnsupportedFormatError):
        registry.load(legacy_doc)

    corrupt = tmp_path / "corrupt.docx"
    corrupt.write_bytes(b"not a zip archive")
    with pytest.raises(DocumentLoadError):
        registry.load(corrupt)

    empty_doc = tmp_path / "empty.docx"
    Document().save(str(empty_doc))
    with pytest.raises(EmptyDocumentError):
        registry.load(empty_doc)

    # Archive decompression limit check
    tiny_limit_loader = DOCXLoader(max_uncompressed_bytes=10)
    sample = _make_sample_docx(tmp_path / "sample.docx")
    with pytest.raises(FileSizeLimitError, match="uncompressed size"):
        tiny_limit_loader.load(sample)


@pytest.mark.integration
@pytest.mark.postgres
def test_live_docx_and_txt_ingest_and_retrieval(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    docx_path = _make_sample_docx(tmp_path / "expense_policy.docx")
    txt_path = tmp_path / "incident_procedure.txt"
    txt_path.write_text(
        "Incident Response\nEngineers must acknowledge critical P1 incidents within 15 minutes.\n",
        encoding="utf-8",
    )

    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_test_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)

        res_docx = store.ingest_file(docx_path, embedder, tenant_id="m9-tenant")
        res_txt = store.ingest_file(txt_path, embedder, tenant_id="m9-tenant")
        assert res_docx.status == "indexed"
        assert res_txt.status == "indexed"

        q_vec = embedder.embed_query("How quickly must engineers acknowledge critical incidents?")
        hits = store.search_similar(
            q_vec,
            tenant_id="m9-tenant",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
            top_k=2,
        )
        assert hits[0].document_name == "incident_procedure.txt"
        assert hits[0].file_format == "txt"
        assert hits[0].source_location == "lines 1-2"

        context, citations = build_context_and_citations(hits)
        assert 'location="lines 1-2"' in context
        assert citations[0].source_location == "lines 1-2"
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()
