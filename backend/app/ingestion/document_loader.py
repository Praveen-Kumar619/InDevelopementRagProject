"""Unified multi-format document representation, loader interface, and registry."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from app.ingestion.exceptions import (
    DocumentLoadError,
    EmptyDocumentError,
    FileSizeLimitError,
    UnsupportedFormatError,
)
from app.ingestion.pdf_loader import PageRecord, compute_file_hash, extract_pages

DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MiB


@dataclass(frozen=True)
class SourceLocation:
    """Format-accurate provenance location for a document unit or table."""

    unit_type: str  # e.g. "page", "paragraph", "line_range", "image", "table"
    unit_index: int  # 1-indexed order within the document
    label: str  # Human-readable citation label (e.g. "page 2", "lines 15-23")
    page_number: int | None = None
    section_title: str | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    table_id: str | None = None

    def __post_init__(self) -> None:
        if not self.unit_type or not self.unit_type.strip():
            raise ValueError("SourceLocation.unit_type must be non-empty.")
        if self.unit_index < 1:
            raise ValueError("SourceLocation.unit_index must be >= 1.")
        if not self.label or not self.label.strip():
            raise ValueError("SourceLocation.label must be non-empty.")


@dataclass(frozen=True)
class TableRecord:
    """Structured table extracted from a document while preserving row/column order."""

    table_id: str
    source_location: SourceLocation
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    caption: str | None = None
    document_order: int = 0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceUnit:
    """A single extracted unit of a document (page, section/paragraph group, line range, image, or table)."""

    document_id: str
    document_name: str
    document_version: int
    tenant_id: str
    content_hash: str
    file_format: str
    unit_index: int
    total_units: int
    source_location: SourceLocation
    text: str
    raw_text: str | None = None
    cleaned_text: str | None = None
    extraction_method: str = "native_text"
    section_title: str | None = None
    heading_path: tuple[str, ...] = ()
    tables: tuple[TableRecord, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_page_record(self) -> PageRecord:
        """Convert this SourceUnit into a backward-compatible PageRecord."""
        return PageRecord(
            document_name=self.document_name,
            page_number=self.unit_index,
            total_pages=self.total_units,
            text=self.text,
            document_id=self.document_id,
            content_hash=self.content_hash,
            document_version=self.document_version,
            tenant_id=self.tenant_id,
            raw_text=self.raw_text,
            file_format=self.file_format,
            source_unit_type=self.source_location.unit_type,
            source_location=self.source_location.label,
            section_title=self.section_title,
            extraction_method=self.extraction_method,
            physical_page_number=self.source_location.page_number,
        )


@dataclass(frozen=True)
class LoadedDocument:
    """Unified output of any DocumentLoader."""

    document_id: str
    document_name: str
    document_version: int
    tenant_id: str
    content_hash: str
    file_format: str
    total_units: int
    units: tuple[SourceUnit, ...]
    tables: tuple[TableRecord, ...] = ()
    warnings: tuple[str, ...] = ()
    extraction_metadata: tuple[tuple[str, Any], ...] = field(default_factory=tuple)
    extraction_status: str = "complete"  # "complete", "partial", "ocr_unavailable"

    def to_page_records(self) -> list[PageRecord]:
        """Convert all units to backward-compatible PageRecord objects."""
        return [unit.to_page_record() for unit in self.units]


@runtime_checkable
class DocumentLoader(Protocol):
    """Protocol implemented by all format-specific document loaders."""

    format_name: str
    supported_extensions: tuple[str, ...]

    def load(
        self,
        path: Path,
        *,
        document_id: str | None = None,
        document_version: int = 1,
        tenant_id: str = "default",
    ) -> LoadedDocument: ...


class PDFLoader:
    """Unified DocumentLoader adapter around PyMuPDF native PDF extraction with optional OCR fallback and table extraction."""

    format_name = "pdf"
    supported_extensions: tuple[str, ...] = (".pdf",)

    def __init__(
        self,
        *,
        ocr_config: Any | None = None,
        extract_tables: bool = True,
        max_table_chars: int = 1200,
    ) -> None:
        self.ocr_config = ocr_config
        self.extract_tables = extract_tables
        self.max_table_chars = max_table_chars

    def load(
        self,
        path: Path,
        *,
        document_id: str | None = None,
        document_version: int = 1,
        tenant_id: str = "default",
    ) -> LoadedDocument:
        import pymupdf

        pages = extract_pages(
            path,
            document_id=document_id,
            document_version=document_version,
            tenant_id=tenant_id,
        )
        if not pages:
            raise EmptyDocumentError(f"PDF has 0 pages: {path.name}")

        first = pages[0]
        ocr_cfg = self.ocr_config
        ocr_ready = False
        if ocr_cfg is not None and getattr(ocr_cfg, "enabled", False):
            from app.ingestion.ocr import is_ocr_available

            ocr_ready = is_ocr_available(getattr(ocr_cfg, "tesseract_cmd", None))

        raw_units: list[dict[str, Any]] = []
        all_tables: list[TableRecord] = []
        doc_warnings: list[str] = []
        ocr_pages_used = 0
        extraction_status = "complete"

        min_chars = ocr_cfg.min_native_chars if ocr_cfg else 25
        needs_page_inspection = any(
            len("".join(p.text.split())) < min_chars for p in pages
        )
        pdf_doc = pymupdf.open(path) if (needs_page_inspection or self.extract_tables) else None
        try:
            for p in pages:
                native_non_ws = len("".join(p.text.split()))
                text = p.text
                method = p.extraction_method
                unit_warnings: list[str] = []
                page_tables: list[TableRecord] = []

                if pdf_doc is not None and native_non_ws < (ocr_cfg.min_native_chars if ocr_cfg else 25):
                    if ocr_ready and ocr_pages_used < ocr_cfg.max_pages:
                        from PIL import Image

                        from app.ingestion.ocr import is_image_visually_blank, run_ocr_on_pil_image

                        page_obj = pdf_doc[p.page_number - 1]
                        rect = page_obj.rect
                        est_w = int((rect.width / 72.0) * ocr_cfg.render_dpi)
                        est_h = int((rect.height / 72.0) * ocr_cfg.render_dpi)
                        if est_w * est_h > ocr_cfg.max_image_pixels:
                            extraction_status = "partial"
                            unit_warnings.append(
                                f"Skipped OCR on page {p.page_number}: estimated {est_w}x{est_h} pixels exceeds limit."
                            )
                        else:
                            pix = page_obj.get_pixmap(dpi=ocr_cfg.render_dpi)
                            mode = "RGBA" if pix.alpha else "RGB"
                            img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
                            if is_image_visually_blank(img):
                                if not text:
                                    method = "blank_page"
                            else:
                                ocr_pages_used += 1
                                try:
                                    ocr_res = run_ocr_on_pil_image(img, ocr_cfg)
                                    if ocr_res.text:
                                        text = ocr_res.text
                                        method = "tesseract_ocr"
                                    unit_warnings.extend(ocr_res.warnings)
                                    if ocr_res.mean_confidence is not None:
                                        unit_warnings.append(
                                            f"ocr_mean_confidence={ocr_res.mean_confidence:.1f}"
                                        )
                                except Exception as ocr_err:
                                    extraction_status = "partial"
                                    unit_warnings.append(
                                        f"OCR failed on page {p.page_number}: {type(ocr_err).__name__}"
                                    )
                    elif ocr_ready and ocr_pages_used >= ocr_cfg.max_pages:
                        extraction_status = "partial"
                        unit_warnings.append(
                            f"Skipped OCR on page {p.page_number}: reached max_pages={ocr_cfg.max_pages}."
                        )
                    elif ocr_cfg is None or not getattr(ocr_cfg, "enabled", False) or not ocr_ready:
                        # Distinguish blank pages vs image-only pages needing OCR
                        if pdf_doc is not None and pdf_doc[p.page_number - 1].get_images(full=False):
                            extraction_status = "ocr_unavailable"
                            unit_warnings.append("Native text insufficient and local OCR is unavailable or disabled.")
                elif (
                    pdf_doc is not None
                    and self.extract_tables
                    and native_non_ws >= (ocr_cfg.min_native_chars if ocr_cfg else 25)
                ):
                    from app.ingestion.table_extractor import (
                        extract_pdf_page_tables,
                        split_oversized_table,
                    )

                    page_obj = pdf_doc[p.page_number - 1]
                    page_tables, non_table_text, tbl_warnings = extract_pdf_page_tables(
                        page_obj,
                        document_id=p.document_id,
                        document_version=p.document_version,
                        page_number=p.page_number,
                        starting_unit_index=len(raw_units) + 1,
                    )
                    unit_warnings.extend(tbl_warnings)
                    if page_tables:
                        all_tables.extend(page_tables)
                        text = non_table_text

                doc_warnings.extend(unit_warnings)
                if text or not page_tables:
                    raw_units.append(
                        {
                            "unit_type": "page",
                            "label": f"page {p.page_number}",
                            "page_number": p.page_number,
                            "table_id": None,
                            "tables": (),
                            "text": text,
                            "method": method,
                            "warnings": tuple(unit_warnings),
                        }
                    )

                if page_tables:
                    from app.ingestion.table_extractor import split_oversized_table

                    for tbl in page_tables:
                        for piece in split_oversized_table(tbl, max_chars=self.max_table_chars):
                            raw_units.append(
                                {
                                    "unit_type": "table",
                                    "label": piece.location_label,
                                    "page_number": p.page_number,
                                    "table_id": tbl.table_id,
                                    "tables": (tbl,),
                                    "text": piece.text,
                                    "method": "pdf_table_structured",
                                    "warnings": (),
                                }
                            )
        finally:
            if pdf_doc is not None:
                pdf_doc.close()

        total_units = len(raw_units)
        units = tuple(
            SourceUnit(
                document_id=first.document_id,
                document_name=first.document_name,
                document_version=first.document_version,
                tenant_id=first.tenant_id,
                content_hash=first.content_hash,
                file_format="pdf",
                unit_index=idx,
                total_units=total_units,
                source_location=SourceLocation(
                    unit_type=str(item["unit_type"]),
                    unit_index=idx,
                    label=str(item["label"]),
                    page_number=item["page_number"],
                    table_id=item["table_id"],
                ),
                text=str(item["text"]),
                raw_text=str(item["text"]),
                extraction_method=str(item["method"]),
                tables=item["tables"],
                warnings=item["warnings"],
            )
            for idx, item in enumerate(raw_units, start=1)
        )

        return LoadedDocument(
            document_id=first.document_id,
            document_name=first.document_name,
            document_version=first.document_version,
            tenant_id=first.tenant_id,
            content_hash=first.content_hash,
            file_format="pdf",
            total_units=total_units,
            units=units,
            tables=tuple(all_tables),
            warnings=tuple(doc_warnings),
            extraction_status=extraction_status,
        )


class DocumentLoaderRegistry:
    """Registry mapping file extensions (case-insensitive) to DocumentLoader instances."""

    def __init__(self, *, max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES) -> None:
        if max_file_size_bytes < 1:
            raise ValueError("max_file_size_bytes must be >= 1.")
        self._loaders: dict[str, DocumentLoader] = {}
        self.max_file_size_bytes = max_file_size_bytes

    def register(self, loader: DocumentLoader) -> None:
        """Register a loader for all of its declared extensions."""
        if not loader.supported_extensions:
            raise ValueError(f"Loader {loader!r} declares no supported_extensions.")
        for ext in loader.supported_extensions:
            normalized = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            self._loaders[normalized] = loader

    def supported_extensions(self) -> tuple[str, ...]:
        """Return sorted list of registered file extensions."""
        return tuple(sorted(self._loaders.keys()))

    def supports(self, path: str | Path) -> bool:
        """Return True if a loader is registered for the path's extension."""
        return Path(path).suffix.lower() in self._loaders

    def get_loader(self, path: str | Path) -> DocumentLoader:
        """Return the loader for `path` or raise UnsupportedFormatError."""
        ext = Path(path).suffix.lower()
        loader = self._loaders.get(ext)
        if loader is None:
            supported = ", ".join(self.supported_extensions()) or "(none)"
            raise UnsupportedFormatError(
                f"Unsupported file format '{ext or '(none)'}' for '{Path(path).name}'. "
                f"Supported extensions: {supported}."
            )
        return loader

    def load(
        self,
        path: str | Path,
        *,
        document_id: str | None = None,
        document_version: int = 1,
        tenant_id: str = "default",
        max_file_size_bytes: int | None = None,
    ) -> LoadedDocument:
        """Validate file existence, size, emptiness, and format, then delegate to loader."""
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"No such file: {target}")

        size_limit = (
            self.max_file_size_bytes if max_file_size_bytes is None else max_file_size_bytes
        )
        file_size = target.stat().st_size
        if file_size == 0:
            raise EmptyDocumentError(f"File is empty (0 bytes): {target.name}")
        if file_size > size_limit:
            raise FileSizeLimitError(
                f"File '{target.name}' ({file_size} bytes) exceeds limit ({size_limit} bytes)."
            )

        loader = self.get_loader(target)
        return loader.load(
            target,
            document_id=document_id,
            document_version=document_version,
            tenant_id=tenant_id,
        )


def compute_extraction_fingerprint(loader: DocumentLoader) -> str:
    """Compute a deterministic hash of extraction-relevant loader settings."""
    payload: dict[str, Any] = {
        "format": loader.format_name,
        "loader_class": type(loader).__name__,
        "loader_version": getattr(loader, "loader_version", "2.1.0"),
        "text_cleaner_version": "1.0.0",
    }
    if hasattr(loader, "extract_tables"):
        payload["extract_tables"] = bool(getattr(loader, "extract_tables"))
    if hasattr(loader, "max_table_chars"):
        payload["max_table_chars"] = int(getattr(loader, "max_table_chars"))
    if hasattr(loader, "encodings"):
        payload["encodings"] = list(getattr(loader, "encodings"))
    ocr_cfg = getattr(loader, "ocr_config", None)
    if ocr_cfg is not None:
        from app.ingestion.ocr import is_ocr_available

        enabled = bool(getattr(ocr_cfg, "enabled", False))
        available = is_ocr_available(getattr(ocr_cfg, "tesseract_cmd", None)) if enabled else False
        payload["ocr"] = {
            "enabled": enabled,
            "available": available,
            "language": getattr(ocr_cfg, "language", "eng"),
            "min_native_chars": getattr(ocr_cfg, "min_native_chars", 25),
            "render_dpi": getattr(ocr_cfg, "render_dpi", 200),
            "preprocess": getattr(ocr_cfg, "preprocess", True),
            "grayscale": getattr(ocr_cfg, "grayscale", True),
            "contrast_factor": getattr(ocr_cfg, "contrast_factor", 1.5),
            "threshold": getattr(ocr_cfg, "threshold", None),
        }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def default_registry(
    *,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ocr_config: Any | None = None,
    extract_tables: bool = True,
) -> DocumentLoaderRegistry:
    """Create a DocumentLoaderRegistry with all built-in loaders registered."""
    from app.ingestion.docx_loader import DOCXLoader
    from app.ingestion.ocr import ImageOCRLoader, OCRConfig
    from app.ingestion.txt_loader import TXTLoader

    active_ocr = ocr_config if ocr_config is not None else OCRConfig()
    registry = DocumentLoaderRegistry(max_file_size_bytes=max_file_size_bytes)
    registry.register(PDFLoader(ocr_config=active_ocr, extract_tables=extract_tables))
    registry.register(DOCXLoader())
    registry.register(TXTLoader())
    registry.register(ImageOCRLoader(ocr_config=active_ocr))
    return registry


__all__ = [
    "DEFAULT_MAX_FILE_SIZE_BYTES",
    "DocumentLoadError",
    "DocumentLoader",
    "DocumentLoaderRegistry",
    "EmptyDocumentError",
    "FileSizeLimitError",
    "LoadedDocument",
    "PDFLoader",
    "SourceLocation",
    "SourceUnit",
    "TableRecord",
    "UnsupportedFormatError",
    "compute_file_hash",
    "default_registry",
]
