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
    pages = [PageRecord("a.pdf", 1, 2, "aa bb cc dd"), PageRecord("a.pdf", 2, 2, "ee")]

    chunks = chunk_pages(pages, size=5, overlap=0)

    assert [c.chunk_id for c in chunks] == ["a.pdf:p1:c1", "a.pdf:p1:c2", "a.pdf:p2:c1"]
    assert [c.page_number for c in chunks] == [1, 1, 2]
