"""Tests for page-level PDF extraction."""

from pathlib import Path

import pymupdf
import pytest

from app.ingestion.pdf_loader import PDFLoadError, extract_pages


def make_pdf(path: Path, page_texts: list[str], **save_options) -> Path:
    """Create a small PDF for a test. An empty string gives a blank page."""
    with pymupdf.open() as document:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        document.save(path, **save_options)
    return path


def test_keeps_text_with_its_page_number(tmp_path):
    pdf = make_pdf(tmp_path / "policy.pdf", ["Alpha page", "Beta page"])

    pages = extract_pages(pdf)

    assert [p.page_number for p in pages] == [1, 2]
    assert "Alpha" in pages[0].text and "Beta" in pages[1].text
    assert all(p.document_name == "policy.pdf" for p in pages)
    assert all(p.total_pages == 2 for p in pages)


def test_blank_page_does_not_shift_numbering(tmp_path):
    pdf = make_pdf(tmp_path / "gap.pdf", ["First", "", "Third"])

    pages = extract_pages(pdf)

    assert pages[1].text == ""
    assert pages[2].page_number == 3


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pages(tmp_path / "absent.pdf")


def test_damaged_file(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"")

    with pytest.raises(PDFLoadError):
        extract_pages(broken)


def test_password_protected_file(tmp_path):
    locked = make_pdf(
        tmp_path / "locked.pdf",
        ["Secret"],
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="user-pass",
        owner_pw="owner-pass",
    )

    with pytest.raises(PDFLoadError):
        extract_pages(locked)


def test_same_filename_gets_distinct_document_ids_and_shared_page_id(tmp_path):
    org_a = tmp_path / "org_a"
    org_b = tmp_path / "org_b"
    org_a.mkdir()
    org_b.mkdir()
    pdf_a = make_pdf(org_a / "policy.pdf", ["Org A page 1", "Org A page 2"])
    pdf_b = make_pdf(org_b / "policy.pdf", ["Org B page 1"])

    pages_a = extract_pages(pdf_a, tenant_id="tenant-a")
    pages_b = extract_pages(pdf_b, tenant_id="tenant-b")

    assert pages_a[0].document_id == pages_a[1].document_id
    assert pages_a[0].document_id != pages_b[0].document_id
    assert pages_a[0].content_hash != pages_b[0].content_hash
    assert pages_a[0].document_name == pages_b[0].document_name == "policy.pdf"
    assert pages_a[0].tenant_id == "tenant-a"
    assert pages_b[0].tenant_id == "tenant-b"


def test_document_id_and_content_hash_are_distinct(tmp_path):
    pdf_1 = make_pdf(tmp_path / "v1.pdf", ["Original content"])
    pdf_2 = make_pdf(tmp_path / "v2.pdf", ["Updated content"])

    pages_v1 = extract_pages(pdf_1, document_id="doc-123", document_version=1)
    pages_v2 = extract_pages(pdf_2, document_id="doc-123", document_version=2)

    assert pages_v1[0].document_id == pages_v2[0].document_id == "doc-123"
    assert pages_v1[0].document_version == 1
    assert pages_v2[0].document_version == 2
    assert pages_v1[0].content_hash != pages_v2[0].content_hash
