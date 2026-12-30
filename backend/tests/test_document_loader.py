"""Unit tests for Milestone 8 unified document loading architecture."""

from pathlib import Path

import pytest

from app.generation.prompts import build_context_and_citations
from app.generation.rag_pipeline import AnswerStatus, answer_from_results, format_rag_answer
from app.generation.ollama_client import OllamaResponse
from app.ingestion.chunker import chunk_pages
from app.ingestion.document_loader import (
    DocumentLoaderRegistry,
    EmptyDocumentError,
    FileSizeLimitError,
    LoadedDocument,
    PDFLoader,
    SourceLocation,
    SourceUnit,
    UnsupportedFormatError,
    default_registry,
)
from app.ingestion.pdf_loader import PDFLoadError
from app.ingestion.text_cleaner import clean_pages
from app.retrieval.vector_search import SearchResult

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_documents"


def test_default_registry_loads_pdf_with_source_locations() -> None:
    registry = default_registry()
    assert ".pdf" in registry.supported_extensions()
    assert registry.supports("policy.PDF")

    pdf_path = SAMPLE_DIR / "hr_leave_policy.pdf"
    loaded = registry.load(pdf_path, tenant_id="tenant-m8")

    assert isinstance(loaded, LoadedDocument)
    assert loaded.file_format == "pdf"
    assert loaded.tenant_id == "tenant-m8"
    assert loaded.total_units == 2
    assert len(loaded.units) == 2
    assert loaded.units[0].source_location == SourceLocation(
        unit_type="page",
        unit_index=1,
        label="page 1",
        page_number=1,
    )
    assert loaded.units[1].source_location.label == "page 2"

    pages = clean_pages(loaded.to_page_records())
    chunks = chunk_pages(pages)
    assert all(c.file_format == "pdf" for c in chunks)
    assert all(c.source_unit_type == "page" for c in chunks)
    assert chunks[0].source_location == "page 1"


def test_registry_rejects_unsupported_empty_and_oversized_files(tmp_path: Path) -> None:
    registry = default_registry(max_file_size_bytes=16)

    unknown = tmp_path / "notes.xyz"
    unknown.write_text("hello", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError, match="Unsupported file format"):
        registry.load(unknown)

    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(EmptyDocumentError, match="empty"):
        registry.load(empty)

    oversized = tmp_path / "big.pdf"
    oversized.write_bytes(b"0" * 32)
    with pytest.raises(FileSizeLimitError, match="exceeds limit"):
        registry.load(oversized)


def test_pdf_load_error_is_document_load_error(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf")
    registry = default_registry()
    with pytest.raises(PDFLoadError):
        registry.load(bad_pdf)


def test_source_unit_to_page_record_preserves_non_pdf_location_and_citations() -> None:
    unit = SourceUnit(
        document_id="doc-txt-1",
        document_name="incident_procedure.txt",
        document_version=1,
        tenant_id="tenant-a",
        content_hash="abc123",
        file_format="txt",
        unit_index=1,
        total_units=1,
        source_location=SourceLocation(
            unit_type="line_range",
            unit_index=1,
            label="lines 15-23",
            line_start=15,
            line_end=23,
        ),
        text="Acknowledge P1 incidents within 15 minutes.",
        raw_text="Acknowledge P1 incidents within 15 minutes.",
        extraction_method="plain_text",
        section_title="P1 Response",
    )
    pages = clean_pages([unit.to_page_record()])
    chunks = chunk_pages(pages)
    assert chunks[0].file_format == "txt"
    assert chunks[0].source_unit_type == "line_range"
    assert chunks[0].source_location == "lines 15-23"

    search_res = SearchResult(
        rank=1,
        score=0.91,
        chunk_id=chunks[0].chunk_id,
        document_id=chunks[0].document_id,
        document_name=chunks[0].document_name,
        document_version=1,
        tenant_id="tenant-a",
        page_number=1,
        text=chunks[0].text,
        file_format=chunks[0].file_format,
        source_unit_type=chunks[0].source_unit_type,
        source_location=chunks[0].source_location,
        section_title=chunks[0].section_title,
    )
    context, citations = build_context_and_citations([search_res])
    assert 'location="lines 15-23"' in context
    assert 'page=' not in context
    assert citations[0].source_location == "lines 15-23"


def test_generation_escapes_untrusted_metadata_and_rejects_citation_only_reply() -> None:
    res = SearchResult(
        rank=1,
        score=0.85,
        chunk_id="d1:v1:p1:c1",
        document_id="d1",
        document_name='evil" doc <script>.txt',
        document_version=1,
        tenant_id="tenant-a",
        page_number=1,
        text="Policy details.",
        file_format="txt",
        source_location="lines 1-3",
    )
    context, _ = build_context_and_citations([res])
    assert '&quot;' in context
    assert '&lt;script&gt;' in context

    class _FakeLLM:
        model = "fake"

        def chat(self, messages, *, temperature=0.0, num_predict=512):
            return OllamaResponse(text="[S1]", model="fake", total_duration_ms=5.0)

    ans = answer_from_results("What is the policy?", [res], _FakeLLM(), tenant_id="tenant-a")
    assert ans.status == AnswerStatus.INVALID_OUTPUT
    assert "only citation tags" in (ans.validation_reason or "")
