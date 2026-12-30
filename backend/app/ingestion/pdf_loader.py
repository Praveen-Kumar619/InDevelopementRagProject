"""Extract text from PDF files, one record per page."""

import argparse
import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.ingestion.exceptions import DocumentLoadError


class PDFLoadError(DocumentLoadError):
    """Raised when a file cannot be read as a PDF."""


@dataclass(frozen=True)
class PageRecord:
    """The text of one source unit (page, section, line range, etc.), plus identity and citation metadata."""

    document_name: str
    page_number: int  # 1-indexed unit order (physical page for PDFs)
    total_pages: int
    text: str
    document_id: str = ""
    content_hash: str = ""
    document_version: int = 1
    tenant_id: str = "default"
    raw_text: str | None = None
    file_format: str = "pdf"
    source_unit_type: str = "page"
    source_location: str | None = None
    section_title: str | None = None
    extraction_method: str = "native_pdf"
    physical_page_number: int | None = None


def compute_file_hash(path: Path, chunk_size: int = 65536) -> str:
    """Return the SHA-256 hex digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def extract_pages(
    pdf_path: str | Path,
    *,
    document_id: str | None = None,
    document_version: int = 1,
    tenant_id: str = "default",
) -> list[PageRecord]:
    """Return one PageRecord for every page, including blank pages.

    A single document_id is shared across all pages of the file. Supply
    `document_id` when ingesting a new version of an existing logical document;
    otherwise a new UUID4 is generated independent of the filename.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    if document_id is not None and not document_id.strip():
        raise ValueError("document_id must be a non-empty string")
    if document_version < 1:
        raise ValueError("document_version must be >= 1")
    if not tenant_id.strip():
        raise ValueError("tenant_id must be a non-empty string")

    doc_id = document_id.strip() if document_id is not None else str(uuid.uuid4())
    file_hash = compute_file_hash(path)

    try:
        with pymupdf.open(path) as document:
            if not document.is_pdf:
                raise PDFLoadError(f"Not a PDF: {path.name}")
            if document.needs_pass:
                raise PDFLoadError(f"Password-protected: {path.name}")
            total = document.page_count
            return [
                PageRecord(
                    document_name=path.name,
                    page_number=number,
                    total_pages=total,
                    text=page.get_text("text", sort=True).strip(),
                    document_id=doc_id,
                    content_hash=file_hash,
                    document_version=document_version,
                    tenant_id=tenant_id,
                )
                for number, page in enumerate(document, start=1)
            ]
    except pymupdf.FileDataError as error:
        raise PDFLoadError(f"Damaged or unreadable: {path.name}") from error


def main() -> None:
    """Print a short summary of every PDF in a folder."""
    parser = argparse.ArgumentParser(description="Extract text from PDFs.")
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder

    pdf_paths = sorted(folder.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDF files found in {folder}")

    for pdf_path in pdf_paths:
        try:
            pages = extract_pages(pdf_path)
        except PDFLoadError as error:
            print(f"SKIPPED {error}")
            continue
        for page in pages:
            preview = " ".join(page.text.split())[:60] or "(no text: blank or scanned)"
            print(
                f"{page.document_name} | page {page.page_number}/{page.total_pages}"
                f" | {len(page.text)} chars | {preview}"
            )


if __name__ == "__main__":
    main()
