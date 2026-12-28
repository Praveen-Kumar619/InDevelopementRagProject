"""Tests for text cleaning."""

from app.ingestion.pdf_loader import PageRecord
from app.ingestion.text_cleaner import clean_pages, clean_text


def test_joins_a_split_word():
    assert clean_text("reim-\nbursement") == "reimbursement"


def test_keeps_real_hyphens():
    assert clean_text("on-\ncall") == "on-call"
    assert clean_text("COVID-\n19") == "COVID-19"
    assert clean_text("e-mail us. e-\nmail") == "e-mail us. e-mail"


def test_tidies_spaces_but_keeps_paragraphs():
    assert clean_text("  Leave   Policy \r\n\r\n\r\n\r\n18\tdays ") == "Leave Policy\n\n18 days"


def test_replaces_ligatures_and_soft_hyphens():
    assert clean_text("\ufb01nance ap\u00ad\nproval") == "finance approval"


def test_does_not_change_numbers_or_symbols():
    text = "INR 20,000 and 10\u00b2 units"
    assert clean_text(text) == text


def test_metadata_is_unchanged():
    page = PageRecord("a.pdf", 2, 5, "too    many")

    cleaned = clean_pages([page])[0]

    assert cleaned == PageRecord("a.pdf", 2, 5, "too many")
    assert page.text == "too    many"
