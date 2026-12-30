"""Plain-text (.txt) document loader with encoding validation and line-range tracking."""

from __future__ import annotations

import uuid
from pathlib import Path

from app.ingestion.document_loader import (
    LoadedDocument,
    SourceLocation,
    SourceUnit,
)
from app.ingestion.exceptions import DocumentLoadError, EmptyDocumentError
from app.ingestion.pdf_loader import compute_file_hash

DEFAULT_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8")


def _decode_text_bytes(raw_bytes: bytes, file_name: str, encodings: tuple[str, ...]) -> tuple[str, str]:
    """Decode raw bytes strictly without silently discarding malformed characters."""
    last_error: UnicodeDecodeError | None = None
    for encoding in encodings:
        try:
            return raw_bytes.decode(encoding, errors="strict"), encoding
        except UnicodeDecodeError as error:
            last_error = error
    raise DocumentLoadError(
        f"Failed to decode '{file_name}' with encodings {encodings}: {last_error}"
    ) from last_error


class TXTLoader:
    """Loader for UTF-8 / UTF-8-BOM plain-text files preserving paragraph line ranges."""

    format_name = "txt"
    supported_extensions: tuple[str, ...] = (".txt",)

    def __init__(self, *, encodings: tuple[str, ...] = DEFAULT_ENCODINGS) -> None:
        if not encodings:
            raise ValueError("encodings must not be empty.")
        self.encodings = encodings

    def load(
        self,
        path: Path,
        *,
        document_id: str | None = None,
        document_version: int = 1,
        tenant_id: str = "default",
    ) -> LoadedDocument:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"No such file: {target}")
        if document_id is not None and not document_id.strip():
            raise ValueError("document_id must be a non-empty string")
        if document_version < 1:
            raise ValueError("document_version must be >= 1")
        if not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")

        raw_bytes = target.read_bytes()
        if len(raw_bytes) == 0:
            raise EmptyDocumentError(f"TXT file is empty: {target.name}")

        decoded, used_encoding = _decode_text_bytes(raw_bytes, target.name, self.encodings)
        normalized_lines = decoded.replace("\r\n", "\n").replace("\r", "\n").split("\n")

        # Group contiguous non-empty lines into paragraph blocks with exact 1-indexed line ranges.
        blocks: list[tuple[int, int, str]] = []
        current_lines: list[str] = []
        block_start = 1

        for line_no, line in enumerate(normalized_lines, start=1):
            if line.strip():
                if not current_lines:
                    block_start = line_no
                current_lines.append(line)
            else:
                if current_lines:
                    blocks.append((block_start, line_no - 1, "\n".join(current_lines)))
                    current_lines = []
        if current_lines:
            blocks.append((block_start, len(normalized_lines), "\n".join(current_lines)))

        if not blocks:
            raise EmptyDocumentError(f"TXT file contains only whitespace: {target.name}")

        doc_id = document_id.strip() if document_id is not None else str(uuid.uuid4())
        file_hash = compute_file_hash(target)
        total_units = len(blocks)

        units = tuple(
            SourceUnit(
                document_id=doc_id,
                document_name=target.name,
                document_version=document_version,
                tenant_id=tenant_id,
                content_hash=file_hash,
                file_format="txt",
                unit_index=idx,
                total_units=total_units,
                source_location=SourceLocation(
                    unit_type="line_range",
                    unit_index=idx,
                    label=f"line {start}" if start == end else f"lines {start}-{end}",
                    line_start=start,
                    line_end=end,
                ),
                text=block_text,
                raw_text=block_text,
                extraction_method=f"plain_text:{used_encoding}",
            )
            for idx, (start, end, block_text) in enumerate(blocks, start=1)
        )

        return LoadedDocument(
            document_id=doc_id,
            document_name=target.name,
            document_version=document_version,
            tenant_id=tenant_id,
            content_hash=file_hash,
            file_format="txt",
            total_units=total_units,
            units=units,
            extraction_metadata=(("encoding", used_encoding),),
        )
