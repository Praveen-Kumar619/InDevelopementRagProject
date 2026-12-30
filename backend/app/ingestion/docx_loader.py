"""DOCX document loader preserving heading hierarchy, paragraphs, lists, and table order."""

from __future__ import annotations

import uuid
import zipfile
from pathlib import Path

from app.ingestion.document_loader import (
    LoadedDocument,
    SourceLocation,
    SourceUnit,
    TableRecord,
)
from app.ingestion.exceptions import DocumentLoadError, EmptyDocumentError, FileSizeLimitError
from app.ingestion.pdf_loader import compute_file_hash
from app.ingestion.table_extractor import serialize_table_rows, split_oversized_table

DEFAULT_MAX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MiB archive bomb guard


def _check_docx_archive_safety(path: Path, max_uncompressed_bytes: int) -> None:
    """Validate ZIP structure and total uncompressed size before opening with python-docx."""
    if not zipfile.is_zipfile(path):
        raise DocumentLoadError(f"Damaged or invalid DOCX archive: {path.name}")
    try:
        with zipfile.ZipFile(path, "r") as zf:
            total_uncompressed = sum(info.file_size for info in zf.infolist())
            if total_uncompressed > max_uncompressed_bytes:
                raise FileSizeLimitError(
                    f"DOCX '{path.name}' uncompressed size ({total_uncompressed} bytes) "
                    f"exceeds limit ({max_uncompressed_bytes} bytes)."
                )
    except zipfile.BadZipFile as error:
        raise DocumentLoadError(f"Corrupted DOCX archive: {path.name}") from error


def _heading_level(style_name: str | None) -> int | None:
    if not style_name:
        return None
    lowered = style_name.strip().lower()
    if lowered == "title":
        return 0
    if lowered.startswith("heading "):
        suffix = lowered.split("heading ", 1)[1].strip()
        if suffix.isdigit():
            return int(suffix)
    return None


def _is_list_paragraph(paragraph: object) -> bool:
    style = getattr(paragraph, "style", None)
    style_name = getattr(style, "name", "") or ""
    if "list" in style_name.lower():
        return True
    p_elem = getattr(paragraph, "_p", None)
    p_pr = getattr(p_elem, "pPr", None) if p_elem is not None else None
    return getattr(p_pr, "numPr", None) is not None


def _serialize_table_rows(headers: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> str:
    """Serialize a DOCX table into header-aware text preserving row-column associations."""
    lines: list[str] = []
    if headers:
        lines.append(" | ".join(headers))
        lines.append(" | ".join("---" for _ in headers))
    for row in rows:
        if headers and len(row) == len(headers):
            pairs = [f"{h}: {v}" for h, v in zip(headers, row) if v]
            lines.append("; ".join(pairs) if pairs else " | ".join(row))
        else:
            lines.append(" | ".join(row))
    return "\n".join(lines)


class DOCXLoader:
    """Loader for `.docx` files using python-docx (does not support legacy `.doc`)."""

    format_name = "docx"
    supported_extensions: tuple[str, ...] = (".docx",)

    def __init__(
        self,
        *,
        max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    ) -> None:
        if max_uncompressed_bytes < 1:
            raise ValueError("max_uncompressed_bytes must be >= 1.")
        self.max_uncompressed_bytes = max_uncompressed_bytes

    def load(
        self,
        path: Path,
        *,
        document_id: str | None = None,
        document_version: int = 1,
        tenant_id: str = "default",
    ) -> LoadedDocument:
        try:
            from docx import Document
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError as error:
            raise DocumentLoadError(
                "Missing dependency 'python-docx'. Install it from backend/requirements.txt."
            ) from error

        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"No such file: {target}")
        if document_id is not None and not document_id.strip():
            raise ValueError("document_id must be a non-empty string")
        if document_version < 1:
            raise ValueError("document_version must be >= 1")
        if not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")

        _check_docx_archive_safety(target, self.max_uncompressed_bytes)

        try:
            doc = Document(str(target))
        except Exception as error:
            raise DocumentLoadError(f"Failed to parse DOCX '{target.name}': {error}") from error

        doc_id = document_id.strip() if document_id is not None else str(uuid.uuid4())
        file_hash = compute_file_hash(target)

        heading_stack: list[tuple[int, str]] = []
        current_section: str | None = None
        para_buffer: list[tuple[int, str]] = []
        para_counter = 0
        table_counter = 0
        order_counter = 0

        pending_units: list[dict[str, object]] = []
        all_tables: list[TableRecord] = []

        def flush_paragraphs() -> None:
            nonlocal para_buffer
            if not para_buffer:
                return
            p_start = para_buffer[0][0]
            p_end = para_buffer[-1][0]
            combined = "\n".join(text for _, text in para_buffer)
            para_range = (
                f"paragraph {p_start}" if p_start == p_end else f"paragraphs {p_start}-{p_end}"
            )
            label = f"{current_section}, {para_range}" if current_section else para_range
            pending_units.append(
                {
                    "unit_type": "paragraph",
                    "label": label,
                    "section_title": current_section,
                    "heading_path": tuple(title for _, title in heading_stack),
                    "paragraph_start": p_start,
                    "paragraph_end": p_end,
                    "table_id": None,
                    "tables": (),
                    "text": combined,
                }
            )
            para_buffer = []

        # Walk body children in true document order so paragraphs and tables stay interleaved.
        body = doc.element.body
        for child in body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                para = Paragraph(child, doc)
                raw = para.text.strip()
                if not raw:
                    continue
                para_counter += 1
                level = _heading_level(getattr(para.style, "name", None))
                if level is not None:
                    flush_paragraphs()
                    heading_stack = [item for item in heading_stack if item[0] < level]
                    heading_stack.append((level, raw))
                    current_section = raw
                    para_buffer.append((para_counter, raw))
                else:
                    formatted = f"- {raw}" if _is_list_paragraph(para) else raw
                    para_buffer.append((para_counter, formatted))
            elif tag == "tbl":
                flush_paragraphs()
                table_counter += 1
                order_counter += 1
                tbl = Table(child, doc)
                extracted_rows: list[tuple[str, ...]] = []
                for row in tbl.rows:
                    cells = tuple(" ".join(cell.text.split()) for cell in row.cells)
                    if any(cells):
                        extracted_rows.append(cells)
                if not extracted_rows:
                    continue
                headers = extracted_rows[0]
                data_rows = tuple(extracted_rows[1:])
                table_id = f"{doc_id}:v{document_version}:t{table_counter}"
                loc_label = (
                    f"{current_section}, table {table_counter}"
                    if current_section
                    else f"table {table_counter}"
                )
                unit_idx = len(pending_units) + 1
                loc = SourceLocation(
                    unit_type="table",
                    unit_index=unit_idx,
                    label=loc_label,
                    section_title=current_section,
                    table_id=table_id,
                )
                tbl_rec = TableRecord(
                    table_id=table_id,
                    source_location=loc,
                    headers=headers,
                    rows=data_rows,
                    document_order=order_counter,
                )
                all_tables.append(tbl_rec)
                pending_units.append(
                    {
                        "unit_type": "table",
                        "label": loc_label,
                        "section_title": current_section,
                        "heading_path": tuple(title for _, title in heading_stack),
                        "paragraph_start": None,
                        "paragraph_end": None,
                        "table_id": table_id,
                        "tables": (tbl_rec,),
                        "text": _serialize_table_rows(headers, data_rows),
                    }
                )

        flush_paragraphs()

        if not pending_units:
            raise EmptyDocumentError(f"DOCX contains no extractable text or tables: {target.name}")

        total_units = len(pending_units)
        units = tuple(
            SourceUnit(
                document_id=doc_id,
                document_name=target.name,
                document_version=document_version,
                tenant_id=tenant_id,
                content_hash=file_hash,
                file_format="docx",
                unit_index=idx,
                total_units=total_units,
                source_location=SourceLocation(
                    unit_type=str(item["unit_type"]),
                    unit_index=idx,
                    label=str(item["label"]),
                    section_title=item["section_title"],  # type: ignore[arg-type]
                    paragraph_start=item["paragraph_start"],  # type: ignore[arg-type]
                    paragraph_end=item["paragraph_end"],  # type: ignore[arg-type]
                    table_id=item["table_id"],  # type: ignore[arg-type]
                ),
                text=str(item["text"]),
                raw_text=str(item["text"]),
                extraction_method="python_docx",
                section_title=item["section_title"],  # type: ignore[arg-type]
                heading_path=item["heading_path"],  # type: ignore[arg-type]
                tables=item["tables"],  # type: ignore[arg-type]
            )
            for idx, item in enumerate(pending_units, start=1)
        )

        return LoadedDocument(
            document_id=doc_id,
            document_name=target.name,
            document_version=document_version,
            tenant_id=tenant_id,
            content_hash=file_hash,
            file_format="docx",
            total_units=total_units,
            units=units,
            tables=tuple(all_tables),
        )
