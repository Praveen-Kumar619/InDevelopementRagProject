"""Split pages into overlapping chunks without cutting words."""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from app.ingestion.pdf_loader import PageRecord, extract_pages
from app.ingestion.text_cleaner import clean_pages

DEFAULT_SIZE = 800  # characters
DEFAULT_OVERLAP = 150  # characters


@dataclass(frozen=True)
class Chunk:
    """A searchable piece of one page with unique, collision-free identity."""

    chunk_id: str
    document_id: str
    document_name: str
    document_version: int
    tenant_id: str
    page_number: int
    text: str
    file_format: str = "pdf"
    source_unit_type: str = "page"
    source_location: str | None = None
    section_title: str | None = None
    chunking_strategy: str = "fixed"
    token_count: int | None = None
    physical_page_number: int | None = None


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into pieces of at most `size` characters.

    Neighbouring pieces share up to `overlap` characters of whole words.
    A single word longer than `size` is kept whole.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Need size > 0 and 0 <= overlap < size")

    words = [match.span() for match in re.finditer(r"\S+", text)]
    pieces: list[str] = []
    first = 0
    while first < len(words):
        start = words[first][0]
        last = first
        # Add words while the piece still fits.
        while last + 1 < len(words) and words[last + 1][1] - start <= size:
            last += 1
        end = words[last][1]
        pieces.append(text[start:end])
        if last == len(words) - 1:
            break

        # Step back from the next new word to create the overlap.
        following = last + 1
        next_end = words[following][1]
        while (
            following - 1 > first
            and end - words[following - 1][0] <= overlap
            and next_end - words[following - 1][0] <= size
        ):
            following -= 1
        first = following
    return pieces


def chunk_pages(
    pages: list[PageRecord],
    size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Chunk each page separately so every chunk has exactly one page number."""
    chunks: list[Chunk] = []
    for page in pages:
        if not page.document_id or not page.document_id.strip():
            raise ValueError(
                "PageRecord must have a non-empty document_id to prevent chunk ID collisions"
            )
        for index, piece in enumerate(split_text(page.text, size, overlap), start=1):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.document_id}:v{page.document_version}:p{page.page_number}:c{index}",
                    document_id=page.document_id,
                    document_name=page.document_name,
                    document_version=page.document_version,
                    tenant_id=page.tenant_id,
                    page_number=page.page_number,
                    text=piece,
                    file_format=page.file_format,
                    source_unit_type=page.source_unit_type,
                    source_location=page.source_location or f"page {page.page_number}",
                    section_title=page.section_title,
                    chunking_strategy="fixed",
                    physical_page_number=page.physical_page_number,
                )
            )
    return chunks


def main() -> None:
    """Load, clean and chunk every PDF in a folder, then print the chunks."""
    parser = argparse.ArgumentParser(description="Show the chunks of some PDFs.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args()

    chunks: list[Chunk] = []
    for pdf_path in sorted(args.folder.glob("*.pdf")):
        pages = clean_pages(extract_pages(pdf_path))
        chunks.extend(chunk_pages(pages, args.size, args.overlap))

    for chunk in chunks:
        print(
            f"[{chunk.chunk_id}] ({chunk.document_name} p{chunk.page_number}) "
            f"{' '.join(chunk.text.split())}"
        )
    print(f"Total chunks: {len(chunks)}")


if __name__ == "__main__":
    main()
