"""Tests for text cleaning."""

from app.ingestion.pdf_loader import PageRecord
from app.ingestion.text_cleaner import clean_pages, clean_text


def test_joins_a_split_word():
    assert clean_text("reim-\nbursement") == "reimbursement"


def test_keeps_real_hyphens():
    assert clean_text("on-\ncall") == "on-call"
    assert clean_text("COVID-\n19") == "COVID-19"
    assert clean_text("e-mail us. e-\nmail") == "e-mail us. e-mail"


def test_keeps_meaningful_compound_hyphens_and_acronyms():
    assert clean_text("risk-\nbased") == "risk-based"
    assert clean_text("long-\nterm") == "long-term"
    assert clean_text("multi-\nfactor") == "multi-factor"
    assert clean_text("HR-\npolicy") == "HR-policy"


def test_tidies_spaces_but_keeps_paragraphs():
    assert clean_text("  Leave   Policy \r\n\r\n\r\n\r\n18\tdays ") == "Leave Policy\n\n18 days"


def test_replaces_ligatures_and_soft_hyphens():
    assert clean_text("\ufb01nance ap\u00ad\nproval") == "finance approval"


def test_does_not_change_numbers_or_symbols():
    text = "INR 20,000 and 10\u00b2 units"
    assert clean_text(text) == text


def test_metadata_is_unchanged_and_raw_text_is_preserved():
    page = PageRecord("a.pdf", 2, 5, "too    many", document_id="doc-1")

    cleaned = clean_pages([page])[0]

    assert cleaned.text == "too many"
    assert cleaned.raw_text == "too    many"
    assert cleaned.document_name == "a.pdf"
    assert cleaned.page_number == 2
    assert cleaned.total_pages == 5
    assert cleaned.document_id == "doc-1"
    assert page.text == "too    many"
