"""Unit and optional live PostgreSQL/pgvector integration tests."""

import os
from pathlib import Path

import numpy as np
import pytest

from app.embeddings.embedder import DEFAULT_MODEL_NAME, EmbeddedChunk, LocalEmbedder
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_loader import extract_pages
from app.ingestion.text_cleaner import clean_pages
from app.retrieval.vector_search import EmbeddingCompatibilityError, build_vector_index
from app.storage.pgvector_store import (
    DocumentMetadata,
    PgVectorStore,
    StorageError,
    _document_from_pages,
    compare_retrieval,
    connect_pgvector,
    get_database_url,
    validate_chunk_for_storage,
)


class _FakeCursor:
    def __init__(self, rows=None) -> None:
        self.executed: list[tuple[str, object | None]] = []
        self._rows = rows if rows is not None else []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql: str, params=None) -> None:
        self.executed.append((sql, params))

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else (0,)


class _FakeConnection:
    def __init__(self, rows=None) -> None:
        self.cursor_obj = _FakeCursor(rows=rows)
        self.commits = 0

    def cursor(self):
        return self.cursor_obj

    def commit(self) -> None:
        self.commits += 1


def _chunk(
    chunk_id: str,
    vec: np.ndarray | None = None,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    model_revision: str | None = "rev-1",
    dim: int = 384,
    tenant_id: str = "tenant-a",
) -> EmbeddedChunk:
    embedding = (
        np.full((dim,), 1.0 / np.sqrt(dim), dtype=np.float32) if vec is None else vec
    )
    return EmbeddedChunk(
        chunk_id=chunk_id,
        document_id="11111111-1111-1111-1111-111111111111",
        document_name="hr_leave_policy.pdf",
        document_version=1,
        tenant_id=tenant_id,
        page_number=1,
        text="Full-time employees receive 18 days of paid annual leave per year.",
        embedding=embedding,
        model_name=model_name,
        model_revision=model_revision,
        embedding_dimension=int(embedding.shape[0]) if embedding.ndim == 1 else 0,
        normalized=True,
        token_count=15,
    )


def test_get_database_url_explicit_env_and_missing(monkeypatch):
    assert get_database_url("postgresql://u:p@localhost:5432/db") == "postgresql://u:p@localhost:5432/db"
    monkeypatch.setenv("DATABASE_URL", "postgresql://env:pass@localhost:5432/envdb")
    assert get_database_url() == "postgresql://env:pass@localhost:5432/envdb"
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(StorageError, match="DATABASE_URL"):
        get_database_url()


def test_validate_chunk_for_storage_rejects_invalid_vectors_and_metadata():
    valid = _chunk("c1")
    assert validate_chunk_for_storage(valid).shape == (384,)

    with pytest.raises(ValueError, match="zero magnitude"):
        validate_chunk_for_storage(_chunk("c-zero", vec=np.zeros((384,), dtype=np.float32)))

    nan_vec = np.ones((384,), dtype=np.float32)
    nan_vec[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_chunk_for_storage(_chunk("c-nan", vec=nan_vec))

    with pytest.raises(EmbeddingCompatibilityError, match="dimensions"):
        validate_chunk_for_storage(_chunk("c-dim", vec=np.ones((4,), dtype=np.float32)))

    with pytest.raises(EmbeddingCompatibilityError, match="model_name"):
        validate_chunk_for_storage(_chunk("c-model", model_name="   "))


def test_upsert_chunks_rejects_mixed_models_before_writing_sql():
    conn = _FakeConnection()
    store = PgVectorStore(conn)

    with pytest.raises(EmbeddingCompatibilityError, match="mixed models"):
        store.upsert_chunks(
            [_chunk("c1", model_name="model-a"), _chunk("c2", model_name="model-b")]
        )

    assert conn.cursor_obj.executed == []
    assert conn.commits == 0


def test_upsert_document_and_chunks_commits_cleanly():
    conn = _FakeConnection()
    store = PgVectorStore(conn)

    doc = DocumentMetadata(
        document_id="11111111-1111-1111-1111-111111111111",
        document_version=1,
        tenant_id="tenant-a",
        document_name="hr_leave_policy.pdf",
        content_hash="abc123",
        total_pages=2,
    )
    store.upsert_document(doc)
    inserted = store.upsert_chunks([_chunk("c1"), _chunk("c2")])

    assert inserted == 2
    assert conn.commits == 2
    assert len(conn.cursor_obj.executed) == 3  # 1 document + 2 chunks


def test_search_similar_filters_model_tenant_revision_and_maps_results():
    rows = [
        ("c1", "doc-1", "hr_leave_policy.pdf", 1, "tenant-a", 1, "18 days annual leave", 0.72),
    ]
    conn = _FakeConnection(rows=rows)
    store = PgVectorStore(conn)
    query_vec = np.full((384,), 1.0 / np.sqrt(384), dtype=np.float32)

    results = store.search_similar(
        query_vec,
        model_name=DEFAULT_MODEL_NAME,
        top_k=2,
        tenant_id="tenant-a",
        model_revision="rev-1",
    )

    assert len(results) == 1
    assert results[0].rank == 1
    assert results[0].chunk_id == "c1"
    assert results[0].document_name == "hr_leave_policy.pdf"
    assert results[0].tenant_id == "tenant-a"
    assert np.isclose(results[0].score, 0.72)

    sql, params = conn.cursor_obj.executed[0]
    assert "model_name = %s" in sql
    assert "tenant_id = %s" in sql
    assert "model_revision = %s" in sql
    assert "ORDER BY embedding <=> %s::vector ASC, chunk_id ASC" in sql
    assert params[-1] == 2


def test_search_similar_rejects_bad_inputs():
    store = PgVectorStore(_FakeConnection())
    good = np.full((384,), 1.0 / np.sqrt(384), dtype=np.float32)

    with pytest.raises(ValueError, match="top_k"):
        store.search_similar(good, model_name=DEFAULT_MODEL_NAME, top_k=0)
    with pytest.raises(EmbeddingCompatibilityError):
        store.search_similar(np.ones((4,), dtype=np.float32), model_name=DEFAULT_MODEL_NAME)
    with pytest.raises(ValueError, match="zero magnitude"):
        store.search_similar(np.zeros((384,), dtype=np.float32), model_name=DEFAULT_MODEL_NAME)


def test_compare_retrieval_reports_parity_and_score_diff():
    vec = np.full((384,), 1.0 / np.sqrt(384), dtype=np.float32)
    chunk = _chunk("c1", vec=vec, model_revision="rev-1")
    numpy_index = build_vector_index([chunk])

    class _FakeEmbedder:
        model_name = DEFAULT_MODEL_NAME
        model_revision = "rev-1"

        def embed_query(self, query: str) -> np.ndarray:
            return vec

    conn = _FakeConnection(
        rows=[
            ("c1", chunk.document_id, chunk.document_name, 1, "tenant-a", 1, chunk.text, 0.999999),
        ]
    )
    comp = compare_retrieval(
        "vacation days", _FakeEmbedder(), numpy_index, PgVectorStore(conn), top_k=1
    )
    assert comp.exact_rank_match is True
    assert comp.chunk_id_overlap == 1
    assert comp.max_score_diff < 1e-4


@pytest.mark.postgres
def test_live_pgvector_roundtrip_and_numpy_parity():
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; start PostgreSQL+pgvector to run live DB tests.")

    sample_dir = Path(__file__).resolve().parents[2] / "data" / "sample_documents"
    embedder = LocalEmbedder(model_name=DEFAULT_MODEL_NAME, offline_mode=True)

    conn = connect_pgvector(db_url)
    try:
        store = PgVectorStore(conn)
        store.initialize_schema()

        all_embedded = []
        for pdf_path in sorted(sample_dir.glob("*.pdf")):
            pages = clean_pages(extract_pages(pdf_path, tenant_id="test-tenant"))
            doc = _document_from_pages(pages)
            embedded = embedder.embed_chunks(chunk_pages(pages))
            store.upsert_document(doc)
            store.upsert_chunks(embedded)
            all_embedded.extend(embedded)

        numpy_index = build_vector_index(all_embedded)
        comp = compare_retrieval(
            "How many vacation days do employees receive?",
            embedder,
            numpy_index,
            store,
            top_k=3,
            tenant_id="test-tenant",
        )
        assert comp.exact_rank_match is True
        assert comp.max_score_diff < 1e-4
    finally:
        conn.close()

