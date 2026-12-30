"""Local-first OCR engine wrapper, image preprocessing, and CER/WER evaluation metrics."""

from __future__ import annotations

import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.ingestion.document_loader import (
    LoadedDocument,
    SourceLocation,
    SourceUnit,
)
from app.ingestion.exceptions import DocumentLoadError, EmptyDocumentError
from app.ingestion.pdf_loader import compute_file_hash

DEFAULT_MAX_OCR_PAGES = 50
DEFAULT_MAX_IMAGE_PIXELS = 40_000_000
DEFAULT_OCR_TIMEOUT_SECONDS = 30.0
_WINDOWS_TESSERACT_CANDIDATES = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


class OCRError(DocumentLoadError):
    """Raised when local OCR fails or encounters an invalid image."""


class OCRUnavailableError(OCRError):
    """Raised when Tesseract / pytesseract / Pillow are not installed."""


@dataclass(frozen=True)
class OCRConfig:
    """Configuration for local Tesseract OCR and image preprocessing."""

    enabled: bool = True
    language: str = "eng"
    min_native_chars: int = 25
    render_dpi: int = 200
    preprocess: bool = True
    grayscale: bool = True
    contrast_factor: float = 1.5
    threshold: int | None = None
    auto_orient: bool = True
    max_pages: int = DEFAULT_MAX_OCR_PAGES
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    timeout_seconds: float = DEFAULT_OCR_TIMEOUT_SECONDS
    tesseract_cmd: str | None = None

    def __post_init__(self) -> None:
        if self.min_native_chars < 0:
            raise ValueError("min_native_chars must be >= 0.")
        if self.render_dpi < 72 or self.render_dpi > 600:
            raise ValueError("render_dpi must be between 72 and 600.")
        if self.max_pages < 1:
            raise ValueError("max_pages must be >= 1.")
        if self.max_image_pixels < 1:
            raise ValueError("max_image_pixels must be >= 1.")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")
        if self.threshold is not None and not (0 <= self.threshold <= 255):
            raise ValueError("threshold must be between 0 and 255.")


@dataclass(frozen=True)
class OCRResult:
    """Structured output and genuine provenance from a local OCR pass."""

    text: str
    engine: str
    language: str
    mean_confidence: float | None
    preprocessing_applied: tuple[str, ...]
    processing_ms: float
    warnings: tuple[str, ...] = ()


def resolve_tesseract_cmd(explicit_cmd: str | None = None) -> str | None:
    """Find the local tesseract executable without modifying global system state."""
    if explicit_cmd and Path(explicit_cmd).is_file():
        return explicit_cmd
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in _WINDOWS_TESSERACT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def is_ocr_available(explicit_cmd: str | None = None) -> bool:
    """Return True if Pillow, pytesseract, and the local tesseract binary are available."""
    try:
        import PIL.Image  # noqa: F401
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return resolve_tesseract_cmd(explicit_cmd) is not None


def _require_ocr_stack(config: OCRConfig) -> tuple[Any, Any, Any, Any, str]:
    try:
        import pytesseract
        from PIL import Image, ImageEnhance, ImageOps, ImageStat
    except ImportError as error:
        raise OCRUnavailableError(
            "OCR requires 'pytesseract' and 'Pillow'. Install them to enable local OCR."
        ) from error

    cmd = resolve_tesseract_cmd(config.tesseract_cmd)
    if cmd is None:
        raise OCRUnavailableError(
            "Tesseract OCR executable not found. Install Tesseract locally or set TESSERACT_CMD."
        )
    pytesseract.pytesseract.tesseract_cmd = cmd
    Image.MAX_IMAGE_PIXELS = config.max_image_pixels
    return pytesseract, Image, ImageEnhance, ImageOps, ImageStat


def is_image_visually_blank(image: Any, *, stddev_threshold: float = 1.5) -> bool:
    """Return True if an image is virtually uniform (legitimately blank page)."""
    from PIL import ImageStat

    gray = image.convert("L")
    stddev = ImageStat.Stat(gray).stddev[0]
    return float(stddev) < stddev_threshold


def preprocess_pil_image(image: Any, config: OCRConfig) -> tuple[Any, tuple[str, ...]]:
    """Apply configurable, lightweight preprocessing to a PIL Image."""
    from PIL import ImageEnhance, ImageOps

    steps: list[str] = []
    img = image
    if config.auto_orient:
        img = ImageOps.exif_transpose(img)
        steps.append("exif_orient")

    if not config.preprocess:
        return img, tuple(steps)

    if config.grayscale:
        img = img.convert("L")
        steps.append("grayscale")

    if config.contrast_factor != 1.0:
        img = ImageEnhance.Contrast(img).enhance(config.contrast_factor)
        steps.append(f"contrast({config.contrast_factor})")

    if config.threshold is not None:
        gray = img if img.mode == "L" else img.convert("L")
        thresh = config.threshold
        img = gray.point(lambda p: 255 if p > thresh else 0)
        steps.append(f"threshold({thresh})")

    return img, tuple(steps)


def run_ocr_on_pil_image(image: Any, config: OCRConfig | None = None) -> OCRResult:
    """Run local Tesseract OCR on a PIL Image, preserving real confidence and timing."""
    cfg = config or OCRConfig()
    pytesseract, Image, _, _, _ = _require_ocr_stack(cfg)

    width, height = image.size
    if width * height > cfg.max_image_pixels:
        raise OCRError(
            f"Image pixel count ({width * height}) exceeds limit ({cfg.max_image_pixels})."
        )

    t0 = time.perf_counter()
    processed, steps = preprocess_pil_image(image, cfg)

    warnings: list[str] = []
    try:
        data = pytesseract.image_to_data(
            processed,
            lang=cfg.language,
            timeout=cfg.timeout_seconds,
            output_type=pytesseract.Output.DICT,
        )
        raw_text = pytesseract.image_to_string(
            processed,
            lang=cfg.language,
            timeout=cfg.timeout_seconds,
        )
    except RuntimeError as error:
        raise OCRError(f"Tesseract OCR timed out after {cfg.timeout_seconds}s: {error}") from error
    except Exception as error:
        raise OCRError(f"Tesseract OCR failed: {error}") from error

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Compute mean confidence strictly from genuine Tesseract word confidences (>= 0).
    confs: list[float] = []
    for raw_conf, word in zip(data.get("conf", ()), data.get("text", ())):
        if not str(word).strip():
            continue
        try:
            val = float(raw_conf)
        except (TypeError, ValueError):
            continue
        if val >= 0.0:
            confs.append(val)
    mean_conf = (sum(confs) / len(confs)) if confs else None

    try:
        version = str(pytesseract.get_tesseract_version())
        engine_name = f"tesseract {version}"
    except Exception:
        engine_name = "tesseract"

    cleaned_text = raw_text.strip()
    if not cleaned_text:
        warnings.append("OCR produced no text.")

    return OCRResult(
        text=cleaned_text,
        engine=engine_name,
        language=cfg.language,
        mean_confidence=mean_conf,
        preprocessing_applied=steps,
        processing_ms=elapsed_ms,
        warnings=tuple(warnings),
    )


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Classic dynamic-programming Levenshtein edit distance."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        a_i = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a_i == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cer(reference: str, hypothesis: str, *, normalize: bool = False) -> float:
    """Compute Character Error Rate (edit_distance / len(reference))."""
    ref = " ".join(reference.split()).lower() if normalize else reference
    hyp = " ".join(hypothesis.split()).lower() if normalize else hypothesis
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def compute_wer(reference: str, hypothesis: str, *, normalize: bool = False) -> float:
    """Compute Word Error Rate (word_edit_distance / len(reference_words))."""
    ref_text = " ".join(reference.split()).lower() if normalize else reference
    hyp_text = " ".join(hypothesis.split()).lower() if normalize else hypothesis
    ref_words = ref_text.split()
    hyp_words = hyp_text.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


class ImageOCRLoader:
    """DocumentLoader for PNG and JPEG images using local Tesseract OCR."""

    format_name = "image"
    supported_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg")

    def __init__(self, *, ocr_config: OCRConfig | None = None) -> None:
        self.ocr_config = ocr_config or OCRConfig()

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

        _, Image, _, _, _ = _require_ocr_stack(self.ocr_config)
        try:
            with Image.open(target) as img:
                img.load()
                if is_image_visually_blank(img):
                    raise EmptyDocumentError(f"Image is visually blank: {target.name}")
                ocr_res = run_ocr_on_pil_image(img, self.ocr_config)
        except EmptyDocumentError:
            raise
        except OCRError:
            raise
        except Exception as error:
            raise OCRError(f"Damaged or unreadable image '{target.name}': {error}") from error

        if not ocr_res.text:
            raise EmptyDocumentError(f"OCR extracted no text from image: {target.name}")

        doc_id = document_id.strip() if document_id is not None else str(uuid.uuid4())
        file_hash = compute_file_hash(target)
        ext = target.suffix.lstrip(".").lower()
        fmt = "jpeg" if ext in ("jpg", "jpeg") else ext

        unit = SourceUnit(
            document_id=doc_id,
            document_name=target.name,
            document_version=document_version,
            tenant_id=tenant_id,
            content_hash=file_hash,
            file_format=fmt,
            unit_index=1,
            total_units=1,
            source_location=SourceLocation(
                unit_type="image",
                unit_index=1,
                label="image 1",
            ),
            text=ocr_res.text,
            raw_text=ocr_res.text,
            extraction_method="tesseract_ocr",
            warnings=ocr_res.warnings,
        )
        return LoadedDocument(
            document_id=doc_id,
            document_name=target.name,
            document_version=document_version,
            tenant_id=tenant_id,
            content_hash=file_hash,
            file_format=fmt,
            total_units=1,
            units=(unit,),
            warnings=ocr_res.warnings,
            extraction_metadata=(
                ("ocr_engine", ocr_res.engine),
                ("ocr_language", ocr_res.language),
                ("ocr_mean_confidence", ocr_res.mean_confidence),
                ("ocr_preprocessing", ocr_res.preprocessing_applied),
                ("ocr_processing_ms", round(ocr_res.processing_ms, 2)),
            ),
        )
