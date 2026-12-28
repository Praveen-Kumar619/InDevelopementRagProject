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
