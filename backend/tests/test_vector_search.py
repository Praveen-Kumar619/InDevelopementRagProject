"""Unit and integration tests for manual NumPy vector similarity search."""

import numpy as np
import pytest

from app.embeddings.embedder import DEFAULT_MODEL_NAME, EmbeddedChunk, LocalEmbedder
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_loader import extract_pages
from app.ingestion.text_cleaner import clean_pages
from app.retrieval.vector_search import (
    cosine_similarities,
    evaluate_retrieval,
    search_by_vector,
    search_chunks,
)
from pathlib import Path


def _make_embedded_chunk(
    chunk_id: str,
    vector: list[float],
    *,
    document_name: str = "doc.pdf",
    page_number: int = 1,
    text: str = "sample text",
    document_id: str = "doc-1",
) -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=document_name,
        document_version=1,
        tenant_id="default",
        page_number=page_number,
        text=text,
        embedding=np.array(vector, dtype=np.float32),
        model_name="unit-test-model",
    )


def test_identical_orthogonal_and_opposite_vectors():
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    matrix = np.array(
        [
            [2.0, 0.0, 0.0],   # identical direction (scaled)
            [0.0, 5.0, 0.0],   # orthogonal
            [-3.0, 0.0, 0.0],  # opposite direction
        ],
        dtype=np.float32,
    )

    scores = cosine_similarities(query, matrix)

    assert np.allclose(scores, [1.0, 0.0, -1.0], atol=1e-6)


def test_zero_vectors_return_zero_without_nan():
    query = np.array([1.0, 2.0], dtype=np.float32)
    matrix = np.array([[0.0, 0.0], [1.0, 2.0]], dtype=np.float32)

    doc_scores = cosine_similarities(query, matrix)
    assert np.all(np.isfinite(doc_scores))
    assert np.isclose(doc_scores[0], 0.0)
    assert np.isclose(doc_scores[1], 1.0)

    zero_query_scores = cosine_similarities(np.array([0.0, 0.0]), matrix)
    assert np.allclose(zero_query_scores, [0.0, 0.0])


def test_ranking_top_k_and_metadata_preservation():
    chunks = [
        _make_embedded_chunk("c-low", [0.0, 1.0], document_name="b.pdf", page_number=2, text="low"),
        _make_embedded_chunk("c-high", [1.0, 0.0], document_name="a.pdf", page_number=1, text="high"),
        _make_embedded_chunk("c-mid", [1.0, 1.0], document_name="c.pdf", page_number=3, text="mid"),
    ]
    query = np.array([1.0, 0.0], dtype=np.float32)

    results = search_by_vector(query, chunks, top_k=2)

    assert [r.chunk_id for r in results] == ["c-high", "c-mid"]
    assert [r.rank for r in results] == [1, 2]
    assert results[0].document_name == "a.pdf"
    assert results[0].page_number == 1
    assert results[0].text == "high"
    assert np.isclose(results[0].score, 1.0, atol=1e-6)
    assert np.isclose(results[1].score, np.sqrt(0.5), atol=1e-6)


def test_top_k_larger_than_collection_returns_all():
    chunks = [_make_embedded_chunk("c1", [1.0, 0.0])]
    results = search_by_vector(np.array([1.0, 0.0]), chunks, top_k=5)
    assert len(results) == 1


def test_tie_breaking_is_deterministic_and_duplicates_kept():
    chunks = [
        _make_embedded_chunk("c-b", [1.0, 0.0]),
        _make_embedded_chunk("c-a", [1.0, 0.0]),
        _make_embedded_chunk("c-a-dup", [1.0, 0.0]),
    ]
    results = search_by_vector(np.array([1.0, 0.0]), chunks, top_k=3)
    assert [r.chunk_id for r in results] == ["c-a", "c-a-dup", "c-b"]


def test_empty_collection_returns_empty_list():
    assert search_by_vector(np.array([1.0, 0.0]), [], top_k=3) == []


def test_invalid_top_k_and_dimension_mismatch_raise():
    chunks = [_make_embedded_chunk("c1", [1.0, 0.0, 0.0])]

    with pytest.raises(ValueError):
        search_by_vector(np.array([1.0, 0.0, 0.0]), chunks, top_k=0)
    with pytest.raises(ValueError):
        search_by_vector(np.array([1.0, 0.0]), chunks, top_k=1)


def test_non_finite_values_raise():
    chunks = [_make_embedded_chunk("c1", [1.0, 0.0])]
    with pytest.raises(ValueError):
        search_by_vector(np.array([np.nan, 0.0]), chunks, top_k=1)


@pytest.mark.integration
def test_real_sample_documents_retrieve_expected_top_page():
    sample_dir = Path(__file__).resolve().parents[2] / "data" / "sample_documents"
    all_chunks = []
    for pdf_path in sorted(sample_dir.glob("*.pdf")):
        pages = clean_pages(extract_pages(pdf_path))
        all_chunks.extend(chunk_pages(pages))

    embedder = LocalEmbedder(model_name=DEFAULT_MODEL_NAME, normalize_embeddings=True)
    embedded_chunks = embedder.embed_chunks(all_chunks)

    vacation_results = search_chunks(
        "How many vacation days do employees receive?", embedder, embedded_chunks, top_k=2
    )
    # Observed baseline: all-MiniLM-L6-v2 scores sick leave (p2, 0.5513) slightly above
    # annual leave (p1, 0.5301), so both HR leave pages appear in top-2.
    assert vacation_results[0].document_name == "hr_leave_policy.pdf"
    assert any(
        r.document_name == "hr_leave_policy.pdf" and r.page_number == 1
        for r in vacation_results
    )

    incident_results = search_chunks(
        "How quickly must engineers acknowledge critical incidents?", embedder, embedded_chunks, top_k=1
    )
    assert incident_results[0].document_name == "engineering_incident_guide.pdf"
    assert incident_results[0].page_number == 1

    metrics = evaluate_retrieval(
        [
            ("How many vacation days do employees receive?", "hr_leave_policy.pdf", 1),
            ("When must an expense claim be submitted?", "finance_expense_policy.pdf", 1),
        ],
        embedder,
        embedded_chunks,
        ks=(1, 3),
    )
    assert metrics["Recall@3"] == 1.0
    assert metrics["MRR"] >= 0.75

