"""Extract text from PDF files, one record per page."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import pymupdf


class PDFLoadError(Exception):
    """Raised when a file cannot be read as a PDF."""


@dataclass(frozen=True)
class PageRecord:
    """The text of one page, plus where it came from."""

    document_name: str
    page_number: int  # 1 = first page of the file
    total_pages: int
    text: str


def extract_pages(pdf_path: str | Path) -> list[PageRecord]:
    """Return one PageRecord for every page, including blank pages."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")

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
