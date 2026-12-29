"""Unit and integration tests for aligned manual NumPy vector similarity search."""

from pathlib import Path

import numpy as np
import pytest

from app.embeddings.embedder import DEFAULT_MODEL_NAME, EmbeddedChunk, LocalEmbedder
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_loader import extract_pages
from app.ingestion.text_cleaner import clean_pages
from app.retrieval.vector_search import (
    EmbeddingCompatibilityError,
    VectorIndex,
    build_vector_index,
    compute_ranking_metrics,
    cosine_similarities,
    evaluate_retrieval,
    search_by_vector,
    search_chunks,
    search_index,
)


def _make_embedded_chunk(
    chunk_id: str,
    vector: list[float],
    *,
    document_name: str = "doc.pdf",
    page_number: int = 1,
    text: str = "sample text",
    document_id: str = "doc-1",
    model_name: str = "model-a",
    model_revision: str | None = "rev-1",
    normalized: bool = False,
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
        model_name=model_name,
        model_revision=model_revision,
        embedding_dimension=len(vector),
        normalized=normalized,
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


def test_cosine_similarities_zero_vectors_return_zero_without_nan():
    query = np.array([1.0, 2.0], dtype=np.float32)
    matrix = np.array([[0.0, 0.0], [1.0, 2.0]], dtype=np.float32)

    doc_scores = cosine_similarities(query, matrix)
    assert np.all(np.isfinite(doc_scores))
    assert np.isclose(doc_scores[0], 0.0)
    assert np.isclose(doc_scores[1], 1.0)


def test_index_rejects_zero_document_vector_and_search_rejects_zero_query():
    valid = _make_embedded_chunk("c-valid", [1.0, 0.0])
    zero = _make_embedded_chunk("c-zero", [0.0, 0.0])

    with pytest.raises(ValueError, match="zero magnitude"):
        build_vector_index([valid, zero])

    index = build_vector_index([valid])
    with pytest.raises(ValueError, match="zero magnitude"):
        search_index(np.array([0.0, 0.0], dtype=np.float32), index, top_k=1)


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


def test_vector_index_keeps_alignment_across_reordered_documents_and_is_readonly():
    c1 = _make_embedded_chunk("c1", [1.0, 0.0], document_name="hr.pdf", page_number=1)
    c2 = _make_embedded_chunk("c2", [0.0, 1.0], document_name="finance.pdf", page_number=2)

    index_a = build_vector_index([c1, c2])
    index_b = build_vector_index([c2, c1])

    res_a = search_index(np.array([1.0, 0.0]), index_a, top_k=1)[0]
    res_b = search_index(np.array([1.0, 0.0]), index_b, top_k=1)[0]

    assert res_a.chunk_id == res_b.chunk_id == "c1"
    assert res_a.document_name == res_b.document_name == "hr.pdf"
    assert index_a.matrix.flags.writeable is False
    with pytest.raises(ValueError):
        index_a.matrix[0, 0] = 999.0


def test_rejects_incompatible_model_identities_even_with_same_dimensions():
    chunk_a = _make_embedded_chunk("c1", [1.0, 0.0], model_name="model-a", model_revision="rev-1")
    chunk_b_same_dim = _make_embedded_chunk("c2", [0.0, 1.0], model_name="model-b", model_revision="rev-1")
    chunk_a_other_rev = _make_embedded_chunk("c3", [0.0, 1.0], model_name="model-a", model_revision="rev-2")

    with pytest.raises(EmbeddingCompatibilityError, match="Incompatible model"):
        build_vector_index([chunk_a, chunk_b_same_dim])
    with pytest.raises(EmbeddingCompatibilityError, match="revisions"):
        build_vector_index([chunk_a, chunk_a_other_rev])

    index = build_vector_index([chunk_a])
    with pytest.raises(EmbeddingCompatibilityError, match="Incompatible model"):
        search_index(
            np.array([1.0, 0.0]),
            index,
            top_k=1,
            query_model_name="model-b",
            query_model_revision="rev-1",
        )
    with pytest.raises(EmbeddingCompatibilityError, match="revision"):
        search_index(
            np.array([1.0, 0.0]),
            index,
            top_k=1,
            query_model_name="model-a",
            query_model_revision="rev-9",
        )
    with pytest.raises(EmbeddingCompatibilityError, match="revision"):
        search_index(
            np.array([1.0, 0.0]),
            index,
            top_k=1,
            query_model_name="model-a",
            query_model_revision=None,
        )


def test_vector_index_rejects_truncated_and_bad_norm_metadata():
    truncated_chunk = EmbeddedChunk(
        chunk_id="c-trunc",
        document_id="doc-1",
        document_name="doc.pdf",
        document_version=1,
        tenant_id="default",
        page_number=1,
        text="text",
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        model_name="model-a",
        model_revision="rev-1",
        embedding_dimension=2,
        normalized=True,
        truncated=True,
    )
    with pytest.raises(ValueError, match="truncated"):
        build_vector_index([truncated_chunk])

    bad_norm_chunk = EmbeddedChunk(
        chunk_id="c-norm",
        document_id="doc-1",
        document_name="doc.pdf",
        document_version=1,
        tenant_id="default",
        page_number=1,
        text="text",
        embedding=np.array([2.0, 0.0], dtype=np.float32),
        model_name="model-a",
        model_revision="rev-1",
        embedding_dimension=2,
        normalized=True,
    )
    with pytest.raises(ValueError, match="L2 norm"):
        build_vector_index([bad_norm_chunk])


def test_top_k_larger_than_collection_and_empty_collection():
    chunks = [_make_embedded_chunk("c1", [1.0, 0.0])]
    assert len(search_by_vector(np.array([1.0, 0.0]), chunks, top_k=5)) == 1
    assert search_by_vector(np.array([1.0, 0.0]), [], top_k=3) == []


def test_tie_breaking_is_deterministic_and_duplicates_kept():
    chunks = [
        _make_embedded_chunk("c-b", [1.0, 0.0]),
        _make_embedded_chunk("c-a", [1.0, 0.0]),
        _make_embedded_chunk("c-a-dup", [1.0, 0.0]),
    ]
    results = search_by_vector(np.array([1.0, 0.0]), chunks, top_k=3)
    assert [r.chunk_id for r in results] == ["c-a", "c-a-dup", "c-b"]


def test_vector_index_rejects_duplicate_chunk_ids_and_freezes_matrix():
    c1 = _make_embedded_chunk("dup-id", [1.0, 0.0])
    c2 = _make_embedded_chunk("dup-id", [0.0, 1.0])
    with pytest.raises(ValueError, match="duplicate chunk_ids"):
        build_vector_index([c1, c2])

    mutable = np.array([[1.0, 0.0]], dtype=np.float32)
    direct = VectorIndex(
        chunks=(c1,),
        chunk_ids=("dup-id",),
        matrix=mutable,
        model_name="model-a",
        embedding_dimension=2,
        model_revision="rev-1",
        normalized=False,
    )
    assert direct.matrix.flags.writeable is False
    mutable[0, 0] = 42.0
    assert direct.matrix[0, 0] == 1.0


def test_invalid_top_k_dimension_mismatch_and_non_finite_values_raise():
    chunks = [_make_embedded_chunk("c1", [1.0, 0.0, 0.0])]
    index = build_vector_index(chunks)

    with pytest.raises(ValueError):
        search_index(np.array([1.0, 0.0, 0.0]), index, top_k=0)
    with pytest.raises(EmbeddingCompatibilityError):
        search_index(np.array([1.0, 0.0]), index, top_k=1)
    with pytest.raises(ValueError):
        search_index(np.array([np.nan, 0.0, 0.0]), index, top_k=1)


def test_compute_ranking_metrics_uses_truncated_mrr_at_k():
    ranked = [
        [("a.pdf", 1), ("b.pdf", 1), ("c.pdf", 1)],  # hit at rank 1 -> 1.0
        [("a.pdf", 2), ("b.pdf", 2), ("c.pdf", 2)],  # hit at rank 2 -> 0.5
        [("x.pdf", 1), ("y.pdf", 1), ("z.pdf", 1)],  # miss within top-3 -> 0.0
    ]
    targets = [("a.pdf", 1), ("b.pdf", 2), ("m.pdf", 1)]

    metrics = compute_ranking_metrics(ranked, targets, ks=(1, 3))

    assert np.isclose(metrics["Recall@1"], 1 / 3)
    assert np.isclose(metrics["Recall@3"], 2 / 3)
    assert np.isclose(metrics["MRR@3"], (1.0 + 0.5 + 0.0) / 3)
    assert "MRR" not in metrics

    with pytest.raises(ValueError):
        compute_ranking_metrics(ranked, targets, ks=(0,))
    with pytest.raises(ValueError):
        compute_ranking_metrics(ranked, targets, ks=())


@pytest.mark.integration
def test_real_sample_documents_retrieve_expected_top_page():
    sample_dir = Path(__file__).resolve().parents[2] / "data" / "sample_documents"
    all_chunks = []
    for pdf_path in sorted(sample_dir.glob("*.pdf")):
        pages = clean_pages(extract_pages(pdf_path))
        all_chunks.extend(chunk_pages(pages))

    embedder = LocalEmbedder(model_name=DEFAULT_MODEL_NAME, normalize_embeddings=True)
    embedded_chunks = embedder.embed_chunks(all_chunks)
    index = build_vector_index(embedded_chunks)

    vacation_results = search_chunks(
        "How many vacation days do employees receive?", embedder, index, top_k=2
    )
    assert vacation_results[0].document_name == "hr_leave_policy.pdf"
    assert any(
        r.document_name == "hr_leave_policy.pdf" and r.page_number == 1
        for r in vacation_results
    )

    incident_results = search_chunks(
        "How quickly must engineers acknowledge critical incidents?", embedder, index, top_k=1
    )
    assert incident_results[0].document_name == "engineering_incident_guide.pdf"
    assert incident_results[0].page_number == 1

    metrics = evaluate_retrieval(
        [
            ("How many vacation days do employees receive?", "hr_leave_policy.pdf", 1),
            ("When must an expense claim be submitted?", "finance_expense_policy.pdf", 1),
        ],
        embedder,
        index,
        ks=(1, 3),
    )
    assert metrics["Recall@3"] == 1.0
    assert metrics["MRR@3"] >= 0.75
