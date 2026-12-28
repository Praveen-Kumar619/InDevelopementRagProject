"""Tests for chunking."""

import pytest

from app.ingestion.chunker import chunk_pages, split_text
from app.ingestion.pdf_loader import PageRecord


def test_short_text_is_one_chunk():
    assert split_text("one two", size=50, overlap=10) == ["one two"]


def test_empty_text_gives_no_chunks():
    assert split_text("", size=50, overlap=10) == []


def test_neighbours_overlap_by_whole_words():
    pieces = split_text("aa bb cc dd ee", size=8, overlap=3)

    assert pieces == ["aa bb cc", "cc dd ee"]


def test_no_overlap():
    assert split_text("aa bb cc dd", size=5, overlap=0) == ["aa bb", "cc dd"]


def test_long_word_is_kept_whole_without_repeats():
    pieces = split_text("aa bb abcdefghij cc", size=6, overlap=3)

    assert pieces == ["aa bb", "abcdefghij", "cc"]


@pytest.mark.parametrize("size, overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_settings(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size=size, overlap=overlap)


def test_chunks_stay_on_their_page():
    pages = [
        PageRecord("a.pdf", 1, 2, "aa bb cc dd", document_id="doc-1"),
        PageRecord("a.pdf", 2, 2, "ee", document_id="doc-1"),
    ]

    chunks = chunk_pages(pages, size=5, overlap=0)

    assert [c.chunk_id for c in chunks] == [
        "doc-1:v1:p1:c1",
        "doc-1:v1:p1:c2",
        "doc-1:v1:p2:c1",
    ]
    assert [c.document_id for c in chunks] == ["doc-1", "doc-1", "doc-1"]
    assert [c.document_name for c in chunks] == ["a.pdf", "a.pdf", "a.pdf"]
    assert [c.page_number for c in chunks] == [1, 1, 2]


def test_same_filename_documents_do_not_collide():
    doc_a_pages = [PageRecord("policy.pdf", 1, 1, "Org A leave rules", document_id="uuid-a", tenant_id="org-a")]
    doc_b_pages = [PageRecord("policy.pdf", 1, 1, "Org B leave rules", document_id="uuid-b", tenant_id="org-b")]

    chunks_a = chunk_pages(doc_a_pages, size=100, overlap=0)
    chunks_b = chunk_pages(doc_b_pages, size=100, overlap=0)

    assert chunks_a[0].document_name == chunks_b[0].document_name == "policy.pdf"
    assert chunks_a[0].chunk_id != chunks_b[0].chunk_id
    assert chunks_a[0].tenant_id == "org-a"
    assert chunks_b[0].tenant_id == "org-b"


def test_missing_document_id_raises():
    with pytest.raises(ValueError):
        chunk_pages([PageRecord("a.pdf", 1, 1, "hello")])
