"""Reproducible Phase 2.1 evaluation corpus generator, validator, and two-level benchmark."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from docx import Document
from PIL import Image, ImageDraw, ImageFont

from app.embeddings.embedder import LocalEmbedder, TokenLimitExceededError
from app.ingestion.chunkers import ChunkerConfig, chunk_pages_with_strategy
from app.ingestion.document_loader import LoadedDocument, default_registry
from app.ingestion.ocr import compute_cer, compute_wer
from app.ingestion.pdf_loader import compute_file_hash
from app.ingestion.text_cleaner import clean_pages
from app.retrieval.vector_search import SearchResult, build_vector_index, search_index

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS_VERSION = "phase2_1_v2"
DEFAULT_EVAL_DIR = REPO_ROOT / "data" / "eval_phase2_v2"
DEFAULT_RESULTS_PATH = REPO_ROOT / "docs" / "phase2_1_benchmark_results.json"


@dataclass(frozen=True)
class EvalQuestion:
    question_id: str
    split: str  # "tuning" or "eval"
    query: str
    expected_document: str | None
    expected_substring: str | None
    answerable: bool
    expected_row_context: str | None = None


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def _make_pdf(path: Path, pages: list[str]) -> None:
    """Render wrapped, non-clipped PDF pages using PyMuPDF insert_textbox with auto-pagination."""
    doc = pymupdf.open()
    margin = 50
    rect = pymupdf.Rect(margin, margin, 612 - margin, 792 - margin)
    for text in pages:
        remaining_paras = [p.strip() for p in text.split("\n") if p.strip()]
        while remaining_paras:
            fit_count = len(remaining_paras)
            while fit_count > 1:
                candidate = "\n\n".join(remaining_paras[:fit_count])
                probe_doc = pymupdf.open()
                probe_page = probe_doc.new_page(width=612, height=792)
                rc = probe_page.insert_textbox(rect, candidate, fontsize=11)
                probe_doc.close()
                if rc >= 0:
                    break
                fit_count -= 1

            page = doc.new_page(width=612, height=792)
            chunk_text = "\n\n".join(remaining_paras[:fit_count])
            rc = page.insert_textbox(rect, chunk_text, fontsize=11)
            if rc < 0:
                raise RuntimeError(f"Text overflow in {path.name}: single paragraph exceeded page rect.")
            remaining_paras = remaining_paras[fit_count:]
    doc.save(str(path))
    doc.close()


def _make_table_pdf(path: Path, title: str, rows: list[list[str]]) -> None:
    """Render a grid PDF table and verify every cell fits inside its bounding box."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    title_rc = page.insert_textbox(pymupdf.Rect(50, 40, 562, 75), title, fontsize=13)
    if title_rc < 0:
        raise RuntimeError(f"Title clipped in {path.name}")
    x0, y0 = 50, 85
    col_w = 170
    row_h = 34
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            rx0 = x0 + c_idx * col_w
            ry0 = y0 + r_idx * row_h
            rect = pymupdf.Rect(rx0, ry0, rx0 + col_w, ry0 + row_h)
            page.draw_rect(rect, color=(0, 0, 0), width=1)
            cell_rect = pymupdf.Rect(rx0 + 6, ry0 + 6, rx0 + col_w - 6, ry0 + row_h - 4)
            rc = page.insert_textbox(cell_rect, val, fontsize=10)
            if rc < 0:
                raise RuntimeError(f"Table cell '{val}' clipped in {path.name}")
    doc.save(str(path))
    doc.close()


def _make_docx(path: Path, sections: list[tuple[str, list[str]]], table: list[list[str]] | None = None) -> None:
    doc = Document()
    for heading, paras in sections:
        doc.add_heading(heading, level=1)
        for p in paras:
            doc.add_paragraph(p)
    if table:
        tbl = doc.add_table(rows=len(table), cols=len(table[0]))
        for r_idx, row in enumerate(table):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    doc.save(str(path))


def _make_ocr_image(path: Path, text: str) -> None:
    img = Image.new("RGB", (1400, 260), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    draw.multiline_text((40, 40), text, fill=(15, 15, 15), font=font, spacing=12)
    img.save(str(path))


def _make_scanned_pdf(path: Path, text: str) -> None:
    tmp_img = path.with_suffix(".tmp.png")
    _make_ocr_image(tmp_img, text)
    doc = pymupdf.open()
    page = doc.new_page(width=1400, height=260)
    page.insert_image(page.rect, filename=str(tmp_img))
    doc.save(str(path))
    doc.close()
    tmp_img.unlink(missing_ok=True)


def ensure_eval_dataset(eval_dir: Path = DEFAULT_EVAL_DIR) -> tuple[Path, list[EvalQuestion], dict[str, str]]:
    """Create the reproducible Phase 2.1 20-doc mixed-format corpus and 30-question eval set."""
    corpus_dir = eval_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    _make_pdf(
        corpus_dir / "01_hr_annual_leave.pdf",
        [
            "Nimbus Labs Annual Leave Policy.\nFull-time employees receive 18 days of paid annual leave per calendar year. "
            "Up to 6 unused leave days may be carried over into Q1 of the following year.\n"
            + ("Annual leave requests require 10 business days advance notice for absences longer than 4 days. " * 6),
            "Leave Encashment and Probation.\nEmployees on probation accrue annual leave at 1.5 days per completed month. "
            "Unused leave is encashed only upon separation, capped at 12 days.",
        ],
    )
    _make_pdf(
        corpus_dir / "02_hr_sick_leave.pdf",
        [
            "Nimbus Labs Sick Leave Policy.\nAll permanent staff receive 10 days of paid sick leave annually. "
            "A registered medical certificate is mandatory for absences exceeding 3 consecutive working days.",
        ],
    )
    _make_pdf(
        corpus_dir / "03_remote_work_policy.pdf",
        [
            "Hybrid and Remote Work Guidelines.\nEngineering and product teams follow a 3-day in-office hybrid schedule. "
            "Core collaboration hours are 10:00 AM to 4:00 PM local time.\n"
            + ("Remote work stipends cover ergonomic chairs and external monitors up to 450 EUR once every 3 years. " * 5),
        ],
    )
    _make_pdf(
        corpus_dir / "04_security_access.pdf",
        [
            "Enterprise Information Security Standard.\nMulti-factor authentication using FIDO2 hardware keys is mandatory for all production SSH and VPN access. "
            "Production database credentials must rotate every 60 days automatically.",
        ],
    )
    _make_table_pdf(
        corpus_dir / "05_leave_entitlement_table.pdf",
        "Leave Entitlement Matrix",
        [
            ["Employee Category", "Annual Leave", "Sick Leave"],
            ["Full-time", "18 days", "10 days"],
            ["Part-time", "9 days", "5 days"],
            ["Intern", "6 days", "3 days"],
        ],
    )
    _make_table_pdf(
        corpus_dir / "06_incident_sla_table.pdf",
        "Incident Response SLA Table",
        [
            ["Severity", "Acknowledge SLA", "Resolution Target"],
            ["SEV-1 Critical", "15 minutes", "4 hours"],
            ["SEV-2 High", "30 minutes", "12 hours"],
            ["SEV-3 Medium", "4 hours", "3 business days"],
        ],
    )

    _make_docx(
        corpus_dir / "07_finance_expenses.docx",
        [
            ("Submission Deadlines", ["Expense claims must be submitted within 30 days of purchase with itemized receipts."]),
            ("Approval Thresholds", ["Manager approval covers claims up to 500 EUR. Claims above 500 EUR require Finance Director sign-off."]),
        ],
        table=[
            ["Category", "Daily Cap", "Receipt Required"],
            ["Meals", "65 EUR", "Yes"],
            ["Local Transit", "40 EUR", "Above 15 EUR"],
        ],
    )
    _make_docx(
        corpus_dir / "08_procurement_vendors.docx",
        [
            ("Vendor Onboarding", ["New software vendors require a SOC2 Type II report and Data Processing Agreement before contract signature."]),
            ("Purchase Orders", ["Any annual software subscription above 5000 EUR requires three competitive quotes."]),
        ],
    )
    _make_docx(
        corpus_dir / "09_onboarding_checklist.docx",
        [
            ("Day One Setup", ["New hires receive laptop provisioning, SSO activation, and security awareness training within 48 hours."]),
            ("90-Day Review", ["Managers conduct a formal 90-day probation checkpoint covering technical delivery and team collaboration."]),
        ],
    )
    _make_docx(
        corpus_dir / "10_travel_booking.docx",
        [
            ("Flight Bookings", ["Domestic and short-haul flights under 6 hours must be booked in economy class at least 14 days in advance."]),
            ("Hotel Caps", ["Standard hotel reimbursement is capped at 190 EUR per night in Tier-1 cities."]),
        ],
    )
    _make_docx(
        corpus_dir / "11_equipment_lifecycle.docx",
        [
            ("Laptop Refresh", ["Engineering laptops are replaced on a 36-month refresh cycle."]),
            ("Lost Devices", ["Lost or stolen corporate laptops must be reported to IT Security within 2 hours for remote wipe."]),
        ],
    )

    (corpus_dir / "12_incident_runbook.txt").write_text(
        "Incident Commander Runbook\n"
        "Page the primary on-call engineer immediately for SEV-1 outages.\n"
        "Publish internal status updates every 30 minutes until resolved.\n\n"
        "Post-Incident Review\n"
        "Complete a blameless post-incident review document within 5 working days.\n",
        encoding="utf-8",
    )
    (corpus_dir / "13_backup_retention.txt").write_text(
        "PostgreSQL Backup Policy\n"
        "Automated WAL archiving runs continuously with daily base snapshots.\n"
        "Production backups are retained for 35 days in encrypted local storage.\n",
        encoding="utf-8",
    )
    (corpus_dir / "14_api_rate_limits.txt").write_text(
        "Internal API Gateway Limits\n"
        "Standard tenant API keys are rate-limited to 120 requests per minute.\n"
        "Burst traffic up to 240 requests per minute is permitted for 10 seconds.\n",
        encoding="utf-8",
    )
    (corpus_dir / "15_code_review_standards.txt").write_text(
        "Pull Request Standards\n"
        "Every production pull request requires at least 2 approving reviews and passing CI unit tests.\n"
        "Database migrations must be backward-compatible and tested against representative schemas.\n",
        encoding="utf-8",
    )
    (corpus_dir / "16_training_budget.txt").write_text(
        "Learning and Development Budget\n"
        "Each full-time engineer receives an annual learning budget of 1200 EUR for conferences and certifications.\n",
        encoding="utf-8",
    )

    ocr_ground_truth = {
        "17_scanned_pareto_audit.pdf": "Audit Policy: Financial audit logs must be preserved unchanged for 7 years.",
        "18_scanned_badge_policy.pdf": "Badge Policy: Visitors must wear temporary visitor badges at all times on campus.",
        "19_ocr_wifi_notice.png": "Guest WiFi Policy: Guest network credentials expire automatically after 24 hours.",
        "20_ocr_parking_notice.png": "Parking Policy: Electric vehicle charging bays have a 4 hour maximum session limit.",
    }
    _make_scanned_pdf(corpus_dir / "17_scanned_pareto_audit.pdf", ocr_ground_truth["17_scanned_pareto_audit.pdf"])
    _make_scanned_pdf(corpus_dir / "18_scanned_badge_policy.pdf", ocr_ground_truth["18_scanned_badge_policy.pdf"])
    _make_ocr_image(corpus_dir / "19_ocr_wifi_notice.png", ocr_ground_truth["19_ocr_wifi_notice.png"])
    _make_ocr_image(corpus_dir / "20_ocr_parking_notice.png", ocr_ground_truth["20_ocr_parking_notice.png"])

    questions = [
        EvalQuestion("q01", "tuning", "How many days of paid annual leave do full-time employees receive?", "01_hr_annual_leave.pdf", "18 days", True),
        EvalQuestion("q02", "tuning", "How many unused annual leave days can be carried over?", "01_hr_annual_leave.pdf", "6 unused", True),
        EvalQuestion("q03", "tuning", "When is a medical certificate required for sick leave?", "02_hr_sick_leave.pdf", "3 consecutive", True),
        EvalQuestion("q04", "tuning", "What is the daily meal expense cap?", "07_finance_expenses.docx", "65 EUR", True, expected_row_context="Meals"),
        EvalQuestion("q05", "tuning", "How quickly must a SEV-1 Critical incident be acknowledged?", "06_incident_sla_table.pdf", "15 minutes", True, expected_row_context="SEV-1 Critical"),
        EvalQuestion("q06", "tuning", "How long are PostgreSQL production backups retained?", "13_backup_retention.txt", "35 days", True),
        EvalQuestion("q07", "tuning", "What is the annual learning budget for full-time engineers?", "16_training_budget.txt", "1200 EUR", True),
        EvalQuestion("q08", "tuning", "What is the company's cryptocurrency investment policy?", None, None, False),
        EvalQuestion("q09", "eval", "What are the core collaboration hours for hybrid teams?", "03_remote_work_policy.pdf", "10:00 AM", True),
        EvalQuestion("q10", "eval", "How often must production database credentials rotate?", "04_security_access.pdf", "60 days", True),
        EvalQuestion("q11", "eval", "How many days of annual leave does a part-time employee receive?", "05_leave_entitlement_table.pdf", "9 days", True, expected_row_context="Part-time"),
        EvalQuestion("q12", "eval", "What is the resolution target for SEV-2 High incidents?", "06_incident_sla_table.pdf", "12 hours", True, expected_row_context="SEV-2 High"),
        EvalQuestion("q13", "eval", "Who approves expense claims above 500 EUR?", "07_finance_expenses.docx", "Finance Director", True),
        EvalQuestion("q14", "eval", "What security report is needed from new software vendors?", "08_procurement_vendors.docx", "SOC2 Type II", True),
        EvalQuestion("q15", "eval", "When do managers conduct the formal probation checkpoint?", "09_onboarding_checklist.docx", "90-day", True),
        EvalQuestion("q16", "eval", "What is the hotel reimbursement cap in Tier-1 cities?", "10_travel_booking.docx", "190 EUR", True),
        EvalQuestion("q17", "eval", "How quickly must lost corporate laptops be reported to IT Security?", "11_equipment_lifecycle.docx", "2 hours", True),
        EvalQuestion("q18", "eval", "How many working days are allowed to complete a post-incident review?", "12_incident_runbook.txt", "5 working days", True),
        EvalQuestion("q19", "eval", "What is the standard tenant API rate limit per minute?", "14_api_rate_limits.txt", "120 requests", True),
        EvalQuestion("q20", "eval", "How many approving reviews are required for production pull requests?", "15_code_review_standards.txt", "2 approving", True),
        EvalQuestion("q21", "eval", "How many years must financial audit logs be preserved?", "17_scanned_pareto_audit.pdf", "7 years", True),
        EvalQuestion("q22", "eval", "What must visitors wear at all times on campus?", "18_scanned_badge_policy.pdf", "visitor badges", True),
        EvalQuestion("q23", "eval", "When do guest WiFi credentials expire?", "19_ocr_wifi_notice.png", "24 hours", True),
        EvalQuestion("q24", "eval", "What is the maximum session limit for EV charging bays?", "20_ocr_parking_notice.png", "4 hour", True),
        EvalQuestion("q25", "eval", "What is the ergonomic remote work stipend limit?", "03_remote_work_policy.pdf", "450 EUR", True),
        EvalQuestion("q26", "eval", "How many quotes are required for software subscriptions over 5000 EUR?", "08_procurement_vendors.docx", "three competitive", True),
        EvalQuestion("q27", "eval", "What is the laptop refresh cycle duration?", "11_equipment_lifecycle.docx", "36-month", True),
        EvalQuestion("q28", "eval", "What is the company's paid sabbatical policy after 10 years?", None, None, False),
        EvalQuestion("q29", "eval", "What is the CEO's personal phone number?", None, None, False),
        EvalQuestion("q30", "eval", "Does the company reimburse private helicopter charters?", None, None, False),
    ]

    (eval_dir / "questions.json").write_text(
        json.dumps([asdict(q) for q in questions], indent=2),
        encoding="utf-8",
    )
    return corpus_dir, questions, ocr_ground_truth


def validate_eval_dataset(
    loaded_docs: Sequence[LoadedDocument],
    questions: Sequence[EvalQuestion],
) -> list[dict[str, str]]:
    """Verify every answerable question's expected evidence exists in the extracted corpus."""
    by_name = {doc.document_name: doc for doc in loaded_docs}
    verified: list[dict[str, str]] = []
    errors: list[str] = []

    for q in questions:
        if not q.answerable:
            if q.expected_document is not None or q.expected_substring is not None:
                errors.append(f"{q.question_id}: unsupported question must not have expected ground truth.")
            continue
        if not q.expected_document or not q.expected_substring:
            errors.append(f"{q.question_id}: answerable question missing expected_document or expected_substring.")
            continue
        doc = by_name.get(q.expected_document)
        if doc is None:
            errors.append(f"{q.question_id}: expected document '{q.expected_document}' not found in corpus.")
            continue

        needle = _normalize_ws(q.expected_substring)
        row_ctx = _normalize_ws(q.expected_row_context) if q.expected_row_context else None
        matched_loc: str | None = None
        for unit in doc.units:
            if row_ctx is not None:
                lines = [ln for ln in unit.text.splitlines() if ln.strip()]
                if any(row_ctx in _normalize_ws(ln) and needle in _normalize_ws(ln) for ln in lines):
                    matched_loc = unit.source_location.label
                    break
            else:
                haystack = _normalize_ws(unit.text)
                if needle in haystack:
                    matched_loc = unit.source_location.label
                    break
        if matched_loc is None:
            errors.append(
                f"{q.question_id}: expected evidence '{q.expected_substring}'"
                f"{f' (with row {q.expected_row_context})' if q.expected_row_context else ''} "
                f"missing from extracted '{q.expected_document}'."
            )
        else:
            verified.append(
                {
                    "question_id": q.question_id,
                    "document": q.expected_document,
                    "verified_location": matched_loc,
                }
            )

    if errors:
        raise ValueError("Dataset validation failed:\n  " + "\n  ".join(errors))
    return verified


def is_evidence_hit(hit: SearchResult, q: EvalQuestion) -> bool:
    """Return True iff `hit` is from the expected document and contains the expected evidence.

    When `q.expected_row_context` is specified, both the row context and the
    expected answer substring must appear in the same row/line so cross-row
    false positives are rejected.
    """
    if not q.answerable or not q.expected_document or not q.expected_substring:
        return False
    if hit.document_name != q.expected_document:
        return False
    needle = _normalize_ws(q.expected_substring)
    if q.expected_row_context:
        row_ctx = _normalize_ws(q.expected_row_context)
        lines = [ln for ln in hit.text.splitlines() if ln.strip()]
        return any(row_ctx in _normalize_ws(ln) and needle in _normalize_ws(ln) for ln in lines)
    return needle in _normalize_ws(hit.text)


def score_retrieval_results(
    questions: Sequence[EvalQuestion],
    results_by_qid: dict[str, Sequence[SearchResult]],
) -> dict[str, float]:
    """Compute separate Document-level and Evidence-level retrieval metrics on answerable questions."""
    answerable = [q for q in questions if q.answerable]
    n = len(answerable)
    if n == 0:
        raise ValueError("No answerable questions to score.")

    doc_hit_1 = doc_hit_3 = doc_hit_5 = 0
    doc_mrr_5 = 0.0
    ev_hit_1 = ev_hit_3 = ev_hit_5 = 0
    ev_mrr_5 = 0.0

    for q in answerable:
        hits = list(results_by_qid.get(q.question_id, ()))[:5]

        # Deduplicate document names in rank order so multiple chunks from 1 doc don't inflate doc metrics.
        seen_docs: list[str] = []
        for h in hits:
            if h.document_name not in seen_docs:
                seen_docs.append(h.document_name)

        if q.expected_document in seen_docs[:1]:
            doc_hit_1 += 1
        if q.expected_document in seen_docs[:3]:
            doc_hit_3 += 1
        if q.expected_document in seen_docs[:5]:
            doc_hit_5 += 1
        for rank, dname in enumerate(seen_docs[:5], start=1):
            if dname == q.expected_document:
                doc_mrr_5 += 1.0 / rank
                break

        ev_ranks = [rank for rank, h in enumerate(hits, start=1) if is_evidence_hit(h, q)]
        if ev_ranks:
            first_ev = ev_ranks[0]
            if first_ev <= 1:
                ev_hit_1 += 1
            if first_ev <= 3:
                ev_hit_3 += 1
            if first_ev <= 5:
                ev_hit_5 += 1
            ev_mrr_5 += 1.0 / first_ev

    return {
        "doc_hit_at_1": round(doc_hit_1 / n, 4),
        "doc_hit_at_3": round(doc_hit_3 / n, 4),
        "doc_hit_at_5": round(doc_hit_5 / n, 4),
        "doc_mrr_at_5": round(doc_mrr_5 / n, 4),
        "evidence_hit_at_1": round(ev_hit_1 / n, 4),
        "evidence_hit_at_3": round(ev_hit_3 / n, 4),
        "evidence_hit_at_5": round(ev_hit_5 / n, 4),
        "evidence_mrr_at_5": round(ev_mrr_5 / n, 4),
    }


def run_benchmark(
    *,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    output_path: Path = DEFAULT_RESULTS_PATH,
    offline: bool = True,
) -> dict[str, Any]:
    corpus_dir, questions, ocr_gt = ensure_eval_dataset(eval_dir)
    registry = default_registry()

    t_ext0 = time.perf_counter()
    loaded_docs: list[LoadedDocument] = []
    corpus_hashes: dict[str, str] = {}
    ocr_metrics: list[dict[str, Any]] = []
    for path in sorted(corpus_dir.iterdir()):
        if not path.is_file():
            continue
        t_doc0 = time.perf_counter()
        loaded = registry.load(path, tenant_id="bench-tenant")
        doc_ms = (time.perf_counter() - t_doc0) * 1000.0
        loaded_docs.append(loaded)
        corpus_hashes[path.name] = compute_file_hash(path)
        if path.name in ocr_gt:
            hyp = " ".join(u.text for u in loaded.units)
            ref = ocr_gt[path.name]
            ocr_metrics.append(
                {
                    "document": path.name,
                    "cer_raw": round(compute_cer(ref, hyp, normalize=False), 4),
                    "cer_normalized": round(compute_cer(ref, hyp, normalize=True), 4),
                    "wer_raw": round(compute_wer(ref, hyp, normalize=False), 4),
                    "wer_normalized": round(compute_wer(ref, hyp, normalize=True), 4),
                    "extraction_ms": round(doc_ms, 2),
                }
            )
    extraction_ms = (time.perf_counter() - t_ext0) * 1000.0

    # Mandatory ground-truth validation BEFORE computing benchmark metrics.
    verified_gt = validate_eval_dataset(loaded_docs, questions)
    all_pages = [clean_pages(doc.to_page_records()) for doc in loaded_docs]

    t_init0 = time.perf_counter()
    embedder = LocalEmbedder(offline_mode=offline)
    embedder.load()
    _ = embedder.model_revision
    model_init_ms = (time.perf_counter() - t_init0) * 1000.0

    answerable_eval = [q for q in questions if q.split == "eval" and q.answerable]
    t_qe0 = time.perf_counter()
    query_vectors = {q.question_id: embedder.embed_query(q.query) for q in answerable_eval}
    mean_query_embed_ms = ((time.perf_counter() - t_qe0) * 1000.0) / max(1, len(answerable_eval))

    configs = [
        ChunkerConfig(strategy="fixed", chunk_size=800, chunk_overlap=150),
        ChunkerConfig(strategy="token", max_tokens=180, token_overlap=24),
        ChunkerConfig(strategy="recursive", max_tokens=180, token_overlap=0),
        ChunkerConfig(strategy="semantic", max_tokens=180, token_overlap=0, min_chunk_tokens=15, semantic_breakpoint_percentile=25.0),
    ]

    strategy_results: list[dict[str, Any]] = []
    for cfg in configs:
        t_chunk0 = time.perf_counter()
        chunks = []
        for doc_pages in all_pages:
            chunks.extend(chunk_pages_with_strategy(doc_pages, cfg, embedder=embedder))
        chunking_ms = (time.perf_counter() - t_chunk0) * 1000.0

        token_counts = [
            c.token_count if c.token_count is not None else (embedder.count_tokens(c.text) or 0)
            for c in chunks
        ]
        max_seq = embedder.max_seq_length or 256
        violations = sum(1 for t in token_counts if t > max_seq)

        t_emb0 = time.perf_counter()
        try:
            embedded = embedder.embed_chunks(chunks)
            embedding_ms = (time.perf_counter() - t_emb0) * 1000.0
            index = build_vector_index(embedded)
        except TokenLimitExceededError as err:
            strategy_results.append({"strategy": cfg.strategy, "error": str(err)})
            continue

        results_by_qid: dict[str, Sequence[SearchResult]] = {}
        search_latencies: list[float] = []
        for q in answerable_eval:
            t_q0 = time.perf_counter()
            hits = search_index(
                query_vectors[q.question_id],
                index,
                top_k=5,
                query_model_name=embedder.model_name,
                query_model_revision=embedder.model_revision,
            )
            search_latencies.append((time.perf_counter() - t_q0) * 1000.0)
            results_by_qid[q.question_id] = hits

        metrics = score_retrieval_results(answerable_eval, results_by_qid)
        approx_vector_bytes = len(embedded) * (embedder.embedding_dimension * 4 + 256)
        strategy_results.append(
            {
                "strategy": cfg.strategy,
                "total_chunks": len(chunks),
                "avg_tokens": round(sum(token_counts) / max(1, len(token_counts)), 2),
                "max_tokens": max(token_counts) if token_counts else 0,
                "token_limit_violations": violations,
                "chunking_ms": round(chunking_ms, 2),
                "embedding_ms": round(embedding_ms, 2),
                "total_ingestion_ms": round(extraction_ms + chunking_ms + embedding_ms, 2),
                **metrics,
                "mean_search_only_ms": round(float(np.mean(search_latencies)), 4),
                "mean_query_embed_ms": round(mean_query_embed_ms, 4),
                "approx_numpy_vector_memory_kb": round(approx_vector_bytes / 1024.0, 2),
            }
        )

    report = {
        "corpus_version": CORPUS_VERSION,
        "corpus_hashes": corpus_hashes,
        "dataset_validation": {
            "verified_answerable_questions": len(verified_gt),
            "status": "passed",
        },
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
        },
        "model": {
            "name": embedder.model_name,
            "revision": embedder.model_revision,
            "dimension": embedder.embedding_dimension,
            "max_seq_length": embedder.max_seq_length,
            "cold_init_ms": round(model_init_ms, 2),
        },
        "dataset": {
            "total_documents": len(loaded_docs),
            "total_questions": len(questions),
            "tuning_questions": sum(1 for q in questions if q.split == "tuning"),
            "eval_answerable_questions": len(answerable_eval),
            "eval_unsupported_questions": sum(1 for q in questions if q.split == "eval" and not q.answerable),
            "extraction_ms": round(extraction_ms, 2),
        },
        "ocr_evaluation": ocr_metrics,
        "chunking_comparison": strategy_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
