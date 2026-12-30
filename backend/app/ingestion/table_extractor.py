"""Structured table extraction, header-aware serialization, and oversized table splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.ingestion.document_loader import SourceLocation, TableRecord

DEFAULT_MAX_TABLE_CHARS = 1200


@dataclass(frozen=True)
class TableSerializationResult:
    """One serialized piece of a table (or a row-range split of an oversized table)."""

    table_id: str
    location_label: str
    text: str
    row_start: int
    row_end: int


def serialize_table_rows(
    headers: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    *,
    caption: str | None = None,
) -> str:
    """Serialize table rows into header-aware text preserving row-column associations."""
    lines: list[str] = []
    if caption:
        lines.append(f"Table: {caption}")
    if headers:
        lines.append("Columns: " + " | ".join(headers))
    for row_idx, row in enumerate(rows, start=1):
        if headers and len(row) == len(headers):
            pairs = [f"{h}: {v}" for h, v in zip(headers, row) if v.strip()]
            lines.append(f"Row {row_idx}: " + ("; ".join(pairs) if pairs else " | ".join(row)))
        else:
            lines.append(f"Row {row_idx}: " + " | ".join(row))
    return "\n".join(lines)


def split_oversized_table(
    table: TableRecord,
    *,
    max_chars: int = DEFAULT_MAX_TABLE_CHARS,
) -> list[TableSerializationResult]:
    """Split an oversized table along row boundaries while repeating column headers."""
    if max_chars < 100:
        raise ValueError("max_chars must be >= 100.")

    full_text = serialize_table_rows(table.headers, table.rows, caption=table.caption)
    if len(full_text) <= max_chars or len(table.rows) <= 1:
        return [
            TableSerializationResult(
                table_id=table.table_id,
                location_label=table.source_location.label,
                text=full_text,
                row_start=1 if table.rows else 0,
                row_end=len(table.rows),
            )
        ]

    header_prefix = ""
    if table.caption:
        header_prefix += f"Table: {table.caption}\n"
    if table.headers:
        header_prefix += "Columns: " + " | ".join(table.headers) + "\n"

    results: list[TableSerializationResult] = []
    batch_rows: list[tuple[str, ...]] = []
    batch_start = 1

    for idx, row in enumerate(table.rows, start=1):
        candidate_rows = tuple(batch_rows + [row])
        candidate_text = serialize_table_rows(
            table.headers, candidate_rows, caption=table.caption
        )
        if batch_rows and len(candidate_text) > max_chars:
            row_end = idx - 1
            results.append(
                TableSerializationResult(
                    table_id=table.table_id,
                    location_label=f"{table.source_location.label}, rows {batch_start}-{row_end}",
                    text=serialize_table_rows(
                        table.headers, tuple(batch_rows), caption=table.caption
                    ),
                    row_start=batch_start,
                    row_end=row_end,
                )
            )
            batch_rows = [row]
            batch_start = idx
        else:
            batch_rows.append(row)

    if batch_rows:
        row_end = len(table.rows)
        loc = (
            table.source_location.label
            if not results
            else f"{table.source_location.label}, rows {batch_start}-{row_end}"
        )
        results.append(
            TableSerializationResult(
                table_id=table.table_id,
                location_label=loc,
                text=serialize_table_rows(
                    table.headers, tuple(batch_rows), caption=table.caption
                ),
                row_start=batch_start,
                row_end=row_end,
            )
        )

    return results


def _rects_overlap(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> bool:
    """Return True if two (x0, y0, x1, y1) bounding boxes overlap significantly."""
    ix0 = max(b1[0], b2[0])
    iy0 = max(b1[1], b2[1])
    ix1 = min(b1[2], b2[2])
    iy1 = min(b1[3], b2[3])
    return ix1 > ix0 and iy1 > iy0


def extract_pdf_page_tables(
    page: Any,
    *,
    document_id: str,
    document_version: int,
    page_number: int,
    starting_unit_index: int = 1,
) -> tuple[list[TableRecord], str, list[str]]:
    """Extract structured tables from a PyMuPDF page and return non-table narrative text.

    Returns (tables, non_table_text, warnings).
    """
    warnings: list[str] = []
    tables: list[TableRecord] = []
    table_bboxes: list[tuple[float, float, float, float]] = []

    try:
        finder = page.find_tables()
        raw_tables = getattr(finder, "tables", ()) or ()
    except Exception as error:
        warnings.append(f"PDF table detection failed on page {page_number}: {error}")
        return [], page.get_text("text", sort=True).strip(), warnings

    for t_idx, tbl in enumerate(raw_tables, start=1):
        try:
            extracted = tbl.extract()
        except Exception as error:
            warnings.append(f"Failed to extract table {t_idx} on page {page_number}: {error}")
            continue
        cleaned_rows: list[tuple[str, ...]] = []
        for row in extracted or ():
            cells = tuple(" ".join((cell or "").split()) for cell in row)
            if any(cells):
                cleaned_rows.append(cells)
        if len(cleaned_rows) < 2:
            # Single-row boxes are often layout borders rather than real data tables.
            continue

        # Drop columns that are completely empty across every row (common in border-line artifacts).
        num_cols = max(len(r) for r in cleaned_rows)
        non_empty_cols = [
            c_idx
            for c_idx in range(num_cols)
            if any(c_idx < len(r) and r[c_idx] for r in cleaned_rows)
        ]
        if not non_empty_cols:
            continue
        cleaned_rows = [
            tuple(r[c_idx] if c_idx < len(r) else "" for c_idx in non_empty_cols)
            for r in cleaned_rows
        ]

        table_bboxes.append(tuple(float(v) for v in tbl.bbox))
        headers = cleaned_rows[0]
        data_rows = tuple(cleaned_rows[1:])
        table_id = f"{document_id}:v{document_version}:p{page_number}:t{len(tables) + 1}"
        loc = SourceLocation(
            unit_type="table",
            unit_index=starting_unit_index + len(tables),
            label=f"page {page_number}, table {len(tables) + 1}",
            page_number=page_number,
            table_id=table_id,
        )
        tables.append(
            TableRecord(
                table_id=table_id,
                source_location=loc,
                headers=headers,
                rows=data_rows,
                document_order=len(tables) + 1,
            )
        )

    if not table_bboxes:
        return [], page.get_text("text", sort=True).strip(), warnings

    # Exclude text blocks inside detected table bounding boxes to prevent duplicate content.
    non_table_blocks: list[str] = []
    for block in page.get_text("blocks", sort=True):
        # block = (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:
            continue
        bbox = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
        if any(_rects_overlap(bbox, tb) for tb in table_bboxes):
            continue
        txt = str(block[4]).strip()
        if txt:
            non_table_blocks.append(txt)

    return tables, "\n\n".join(non_table_blocks).strip(), warnings
