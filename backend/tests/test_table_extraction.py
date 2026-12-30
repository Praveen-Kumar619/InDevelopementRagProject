"""Unit and retrieval tests for Milestone 11 structured table extraction."""

from pathlib import Path

import pymupdf
import pytest
from docx import Document

from app.embeddings.embedder import LocalEmbedder
from app.generation.prompts import build_context_and_citations
from app.ingestion.chunker import chunk_pages
from app.ingestion.document_loader import SourceLocation, TableRecord, default_registry
from app.ingestion.table_extractor import serialize_table_rows, split_oversized_table
from app.ingestion.text_cleaner import clean_pages
from app.retrieval.vector_search import build_vector_index, search_index


def _make_pdf_with_table(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 50), "Annual Leave Entitlements Overview", fontsize=14)

    # Draw a crisp 3x2 grid table so PyMuPDF find_tables() detects it cleanly.
    x0, y0 = 50, 90
    col_widths = [200, 150]
    row_height = 30
    rows = [
        ["Employee Category", "Annual Leave"],
        ["Full-time", "18 days"],
        ["Part-time", "9 days"],
    ]
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            rx0 = x0 + sum(col_widths[:c_idx])
            ry0 = y0 + r_idx * row_height
            rect = pymupdf.Rect(rx0, ry0, rx0 + col_widths[c_idx], ry0 + row_height)
            page.draw_rect(rect, color=(0, 0, 0), width=1)
            page.insert_text((rx0 + 8, ry0 + 20), cell, fontsize=11)

    doc.save(str(path))
    doc.close()
    return path


def test_serialize_and_split_oversized_table_repeats_headers() -> None:
    rows = tuple((f"Role-{i}", f"{10 + i} days", f"{100 * i} EUR") for i in range(1, 25))
    tbl = TableRecord(
        table_id="doc-1:v1:p1:t1",
        source_location=SourceLocation(unit_type="table", unit_index=1, label="page 1, table 1", page_number=1, table_id="doc-1:v1:p1:t1"),
        headers=("Employee Category", "Leave Days", "Travel Cap"),
        rows=rows,
    )
    pieces = split_oversized_table(tbl, max_chars=350)
    assert len(pieces) >= 2
    assert all("Columns: Employee Category | Leave Days | Travel Cap" in p.text for p in pieces)
    assert pieces[0].row_start == 1
    assert pieces[-1].row_end == 24
    assert "rows 1-" in pieces[0].location_label


def test_pdf_table_extraction_avoids_duplication_and_preserves_structure(tmp_path: Path) -> None:
    pdf_path = _make_pdf_with_table(tmp_path / "leave_table.pdf")
    loaded = default_registry().load(pdf_path, tenant_id="tbl-tenant")

    assert len(loaded.tables) == 1
    tbl = loaded.tables[0]
    assert tbl.headers == ("Employee Category", "Annual Leave")
    assert ("Full-time", "18 days") in tbl.rows
    assert ("Part-time", "9 days") in tbl.rows

    table_units = [u for u in loaded.units if u.source_location.unit_type == "table"]
    page_units = [u for u in loaded.units if u.source_location.unit_type == "page"]
    assert len(table_units) == 1
    assert "Employee Category: Full-time; Annual Leave: 18 days" in table_units[0].text
    # Narrative page unit should not duplicate the table cells.
    assert "18 days" not in page_units[0].text


@pytest.mark.integration
def test_table_retrieval_preserves_row_column_association(tmp_path: Path) -> None:
    docx_path = tmp_path / "thresholds.docx"
    doc = Document()
    doc.add_heading("Engineering SLA", level=1)
    tbl = doc.add_table(rows=3, cols=3)
    tbl.cell(0, 0).text = "Severity"
    tbl.cell(0, 1).text = "Acknowledge Within"
    tbl.cell(0, 2).text = "Escalation Owner"
    tbl.cell(1, 0).text = "P1 Critical"
    tbl.cell(1, 1).text = "15 minutes"
    tbl.cell(1, 2).text = "On-call Lead"
    tbl.cell(2, 0).text = "P2 Major"
    tbl.cell(2, 1).text = "2 hours"
    tbl.cell(2, 2).text = "Service Owner"
    doc.save(str(docx_path))

    loaded = default_registry().load(docx_path, tenant_id="tbl-ret")
    pages = clean_pages(loaded.to_page_records())
    chunks = chunk_pages(pages)

    embedder = LocalEmbedder(offline_mode=True)
    embedded = embedder.embed_chunks(chunks)
    index = build_vector_index(embedded)

    q_vec = embedder.embed_query("What is the acknowledge time for P2 Major incidents?")
    hits = search_index(
        q_vec,
        index,
        top_k=2,
        query_model_name=embedder.model_name,
        query_model_revision=embedder.model_revision,
    )
    assert "2 hours" in hits[0].text
    assert "P2 Major" in hits[0].text
    context, citations = build_context_and_citations(hits)
    assert "table 1" in (citations[0].source_location or "")
