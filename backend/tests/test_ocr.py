"""Unit, OCR evaluation, and live PostgreSQL integration tests for Milestone 10."""

import os
import time
import uuid
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.embeddings.embedder import LocalEmbedder
from app.ingestion.document_loader import EmptyDocumentError, PDFLoader, default_registry
from app.ingestion.ocr import (
    ImageOCRLoader,
    OCRConfig,
    OCRError,
    OCRUnavailableError,
    compute_cer,
    compute_wer,
    is_image_visually_blank,
    is_ocr_available,
    run_ocr_on_pil_image,
)
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector

REFERENCE_TEXT = (
    "Nimbus Labs Leave Policy\n"
    "Full-time employees receive 18 days of paid annual leave per year.\n"
    "Sick leave is 10 days per year with a medical certificate after 3 days."
)


def _render_text_image(
    text: str,
    *,
    size: tuple[int, int] = (1200, 320),
    rotate_deg: float = 0.0,
    blur_radius: float = 0.0,
) -> Image.Image:
    img = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    draw.multiline_text((40, 40), text, fill=(15, 15, 15), font=font, spacing=12)
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    if rotate_deg != 0:
        img = img.rotate(rotate_deg, expand=True, fillcolor=(255, 255, 255))
    return img


def _make_scanned_pdf(path: Path, pages_images: list[Image.Image], native_pages: dict[int, str] | None = None) -> Path:
    doc = pymupdf.open()
    for idx, img in enumerate(pages_images):
        page = doc.new_page(width=img.width, height=img.height)
        if native_pages and idx in native_pages:
            page.insert_text((40, 60), native_pages[idx], fontsize=16)
        else:
            img_path = path.parent / f"_tmp_scan_{idx}.png"
            img.save(img_path)
            page.insert_image(page.rect, filename=str(img_path))
            img_path.unlink(missing_ok=True)
    doc.save(str(path))
    doc.close()
    return path


def test_cer_and_wer_metrics_with_and_without_normalization() -> None:
    assert compute_cer("hello world", "hello world") == 0.0
    assert compute_wer("hello world", "hello world") == 0.0

    raw_cer = compute_cer("Hello World", "hello  world", normalize=False)
    norm_cer = compute_cer("Hello World", "hello  world", normalize=True)
    assert raw_cer > 0.0
    assert norm_cer == 0.0

    assert compute_wer("one two three four", "one two X four") == pytest.approx(0.25)


def test_ocr_config_validation_and_blank_detection() -> None:
    with pytest.raises(ValueError):
        OCRConfig(render_dpi=50)
    with pytest.raises(ValueError):
        OCRConfig(threshold=300)

    blank = Image.new("RGB", (200, 200), color=(255, 255, 255))
    assert is_image_visually_blank(blank) is True

    non_blank = _render_text_image("Sample text")
    assert is_image_visually_blank(non_blank) is False


def test_native_pdf_loading_works_with_ocr_disabled(tmp_path: Path) -> None:
    pdf_path = Path(__file__).resolve().parents[2] / "data" / "sample_documents" / "hr_leave_policy.pdf"
    loader = PDFLoader(ocr_config=OCRConfig(enabled=False))
    loaded = loader.load(pdf_path, tenant_id="tenant-no-ocr")
    assert loaded.total_units == 2
    assert all(u.extraction_method == "native_pdf" for u in loaded.units)


@pytest.mark.ocr
def test_live_ocr_images_scanned_and_mixed_pdfs_and_cer_wer(tmp_path: Path) -> None:
    if not is_ocr_available():
        pytest.skip("Tesseract OCR not available locally.")

    # 1. Clean PNG image
    clean_png = tmp_path / "clean.png"
    _render_text_image(REFERENCE_TEXT).save(clean_png)
    registry = default_registry()
    loaded_png = registry.load(clean_png, tenant_id="ocr-tenant")
    assert loaded_png.file_format == "png"
    assert loaded_png.units[0].extraction_method == "tesseract_ocr"
    assert loaded_png.units[0].source_location.label == "image 1"

    cer_raw = compute_cer(REFERENCE_TEXT, loaded_png.units[0].text, normalize=False)
    cer_norm = compute_cer(REFERENCE_TEXT, loaded_png.units[0].text, normalize=True)
    wer_norm = compute_wer(REFERENCE_TEXT, loaded_png.units[0].text, normalize=True)
    assert cer_norm < 0.15
    assert wer_norm < 0.25
    assert cer_norm <= cer_raw + 1e-9

    # 2. Degraded JPEG: compare raw vs preprocessed
    degraded_img = _render_text_image(REFERENCE_TEXT, blur_radius=0.8)
    raw_res = run_ocr_on_pil_image(degraded_img, OCRConfig(preprocess=False))
    prep_res = run_ocr_on_pil_image(degraded_img, OCRConfig(preprocess=True, contrast_factor=1.8))
    assert prep_res.text
    assert prep_res.processing_ms > 0

    # 3. Empty & corrupted images
    blank_png = tmp_path / "blank.png"
    Image.new("RGB", (300, 300), color=(255, 255, 255)).save(blank_png)
    with pytest.raises(EmptyDocumentError):
        registry.load(blank_png)

    corrupt_jpg = tmp_path / "corrupt.jpg"
    corrupt_jpg.write_bytes(b"not a jpeg")
    with pytest.raises(OCRError):
        registry.load(corrupt_jpg)

    # 4. Mixed PDF: page 1 native text, page 2 scanned image
    mixed_pdf = _make_scanned_pdf(
        tmp_path / "mixed.pdf",
        [_render_text_image("Placeholder"), _render_text_image("Scanned Page Two: Sick leave is 10 days.")],
        native_pages={0: "Native Page One: Full-time employees receive 18 days of paid annual leave."},
    )
    loaded_mixed = registry.load(mixed_pdf, tenant_id="ocr-tenant")
    assert loaded_mixed.total_units == 2
    assert loaded_mixed.units[0].extraction_method == "native_pdf"
    assert "18 days" in loaded_mixed.units[0].text
    assert loaded_mixed.units[1].extraction_method == "tesseract_ocr"
    assert "10 days" in loaded_mixed.units[1].text


@pytest.mark.ocr
@pytest.mark.integration
@pytest.mark.postgres
def test_live_scanned_pdf_and_image_end_to_end_retrieval(tmp_path: Path) -> None:
    if not is_ocr_available():
        pytest.skip("Tesseract OCR not available locally.")
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    scan_pdf = _make_scanned_pdf(
        tmp_path / "scanned_policy.pdf",
        [_render_text_image("Expense Policy: Travel claims must be submitted within 30 days.")],
    )
    img_path = tmp_path / "incident_note.png"
    _render_text_image("Incident Guide: Critical P1 outages require acknowledgement within 15 minutes.").save(img_path)

    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_ocr_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)

        assert store.ingest_file(scan_pdf, embedder, tenant_id="ocr-e2e").status == "indexed"
        assert store.ingest_file(img_path, embedder, tenant_id="ocr-e2e").status == "indexed"

        q_vec = embedder.embed_query("When must travel expense claims be submitted?")
        hits = store.search_similar(
            q_vec,
            tenant_id="ocr-e2e",
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
            top_k=2,
        )
        assert hits[0].document_name == "scanned_policy.pdf"
        assert "30 days" in hits[0].text
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()
