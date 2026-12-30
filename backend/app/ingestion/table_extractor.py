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
    starting_row_num: int = 1,
) -> str:
    """Serialize table rows into header-aware text preserving original row numbers."""
    lines: list[str] = []
    if caption:
        lines.append(f"Table: {caption}")
    if headers:
        lines.append("Columns: " + " | ".join(headers))
    for offset, row in enumerate(rows):
        row_idx = starting_row_num + offset
        if headers and len(row) == len(headers):
            pairs = [f"{h}: {v}" for h, v in zip(headers, row) if v.strip()]
            lines.append(f"Row {row_idx}: " + ("; ".join(pairs) if pairs else " | ".join(row)))
        else:
            lines.append(f"Row {row_idx}: " + " | ".join(row))
    return "\n".join(lines)


def _split_oversized_single_row(
    table: TableRecord,
    row_num: int,
    row: tuple[str, ...],
    max_chars: int,
) -> list[TableSerializationResult]:
    """Split a single row that exceeds `max_chars` into header-preserving segments."""
    prefix = ""
    if table.caption:
        prefix += f"Table: {table.caption}\n"
    if table.headers:
        prefix += "Columns: " + " | ".join(table.headers) + "\n"
    row_prefix = f"Row {row_num}: "
    avail = max(40, max_chars - len(prefix) - len(row_prefix))

    row_body = (
        "; ".join(f"{h}: {v}" for h, v in zip(table.headers, row) if v.strip())
        if table.headers and len(row) == len(table.headers)
        else " | ".join(row)
    )
    if len(prefix) + len(row_prefix) + len(row_body) <= max_chars:
        return [
            TableSerializationResult(
                table_id=table.table_id,
                location_label=f"{table.source_location.label}, row {row_num}",
                text=prefix + row_prefix + row_body,
                row_start=row_num,
                row_end=row_num,
            )
        ]

    # Split along word boundaries so each segment fits within max_chars.
    words = row_body.split()
    segments: list[TableSerializationResult] = []
    buf: list[str] = []
    for word in words:
        candidate = " ".join(buf + [word])
        if buf and len(candidate) > avail:
            segments.append(
                TableSerializationResult(
                    table_id=table.table_id,
                    location_label=f"{table.source_location.label}, row {row_num}",
                    text=prefix + row_prefix + " ".join(buf),
                    row_start=row_num,
                    row_end=row_num,
                )
            )
            buf = [word]
        else:
            buf.append(word)
    if buf:
        segments.append(
            TableSerializationResult(
                table_id=table.table_id,
                location_label=f"{table.source_location.label}, row {row_num}",
                text=prefix + row_prefix + " ".join(buf),
                row_start=row_num,
                row_end=row_num,
            )
        )
    return segments


def split_oversized_table(
    table: TableRecord,
    *,
    max_chars: int = DEFAULT_MAX_TABLE_CHARS,
) -> list[TableSerializationResult]:
    """Split an oversized table along row boundaries while repeating column headers and original row numbers."""
    if max_chars < 100:
        raise ValueError("max_chars must be >= 100.")

    full_text = serialize_table_rows(table.headers, table.rows, caption=table.caption)
    if len(full_text) <= max_chars:
        return [
            TableSerializationResult(
                table_id=table.table_id,
                location_label=table.source_location.label,
                text=full_text,
                row_start=1 if table.rows else 0,
                row_end=len(table.rows),
            )
        ]

    results: list[TableSerializationResult] = []
    batch_rows: list[tuple[str, ...]] = []
    batch_start = 1

    for idx, row in enumerate(table.rows, start=1):
        candidate_rows = tuple(batch_rows + [row])
        candidate_text = serialize_table_rows(
            table.headers, candidate_rows, caption=table.caption, starting_row_num=batch_start
        )
        if len(candidate_text) > max_chars:
            if batch_rows:
                row_end = idx - 1
                results.append(
                    TableSerializationResult(
                        table_id=table.table_id,
                        location_label=f"{table.source_location.label}, rows {batch_start}-{row_end}",
                        text=serialize_table_rows(
                            table.headers,
                            tuple(batch_rows),
                            caption=table.caption,
                            starting_row_num=batch_start,
                        ),
                        row_start=batch_start,
                        row_end=row_end,
                    )
                )
                batch_rows = []
            # Check if the single row by itself exceeds max_chars
            single_text = serialize_table_rows(
                table.headers, (row,), caption=table.caption, starting_row_num=idx
            )
            if len(single_text) > max_chars:
                results.extend(_split_oversized_single_row(table, idx, row, max_chars))
                batch_start = idx + 1
            else:
                batch_rows = [row]
                batch_start = idx
        else:
            batch_rows.append(row)

    if batch_rows:
        row_end = len(table.rows)
        loc = (
            table.source_location.label
            if not results and batch_start == 1
            else f"{table.source_location.label}, rows {batch_start}-{row_end}"
        )
        results.append(
            TableSerializationResult(
                table_id=table.table_id,
                location_label=loc,
                text=serialize_table_rows(
                    table.headers,
                    tuple(batch_rows),
                    caption=table.caption,
                    starting_row_num=batch_start,
                ),
                row_start=batch_start,
                row_end=row_end,
            )
        )

    return results


def _rects_overlap(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> bool:
    """Return True only when block `b1` has substantial area (>= 50%) inside table `b2`."""
    ix0 = max(b1[0], b2[0])
    iy0 = max(b1[1], b2[1])
    ix1 = min(b1[2], b2[2])
    iy1 = min(b1[3], b2[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    b1_area = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    return (inter_area / b1_area) >= 0.5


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
