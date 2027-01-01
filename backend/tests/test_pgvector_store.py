"""Unit and isolated live PostgreSQL/pgvector integration tests (Milestone 6.1)."""

import os
import uuid
from pathlib import Path

import numpy as np
import pytest

from app.embeddings.embedder import DEFAULT_MODEL_NAME, EmbeddedChunk, LocalEmbedder
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_loader import PageRecord, compute_file_hash, extract_pages
from app.ingestion.text_cleaner import clean_pages
from app.retrieval.vector_search import EmbeddingCompatibilityError, build_vector_index
from app.storage.migrations import MigrationError, apply_migrations, inspect_database
from app.storage.pgvector_store import (
    ChunkConflictError,
    DocumentMetadata,
    PgVectorStore,
    StorageError,
    TenantIsolationError,
    compare_retrieval,
    connect_pgvector,
    get_database_url,
    require_tenant_id,
    validate_chunk_for_storage,
)


class _FakeTx:
    def __init__(self, conn) -> None:
        self.conn = conn

    def __enter__(self):
        self.conn.tx_entered += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.conn.rollbacks += 1
        else:
            self.conn.commits += 1
        return False


class _FakeCursor:
    def __init__(self, rows=None, rowcount: int = 1) -> None:
        self.executed: list[tuple[str, object | None]] = []
        self._rows = rows if rows is not None else []
        self.rowcount = rowcount

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql: str, params=None) -> None:
        self.executed.append((sql, params))

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConnection:
    def __init__(self, rows=None, rowcount: int = 1) -> None:
        self.cursor_obj = _FakeCursor(rows=rows, rowcount=rowcount)
        self.tx_entered = 0
        self.commits = 0
        self.rollbacks = 0

    def transaction(self):
        return _FakeTx(self)

    def cursor(self):
        return self.cursor_obj


def _chunk(
    chunk_id: str,
    vec: np.ndarray | None = None,
    *,
    document_name: str = "hr_leave_policy.pdf",
    model_name: str = DEFAULT_MODEL_NAME,
    model_revision: str | None = "rev-1",
    dim: int = 384,
    tenant_id: str = "tenant-a",
    document_id: str = "11111111-1111-1111-1111-111111111111",
    page_number: int = 1,
    normalized: bool = True,
    truncated: bool = False,
    token_count: int | None = 15,
) -> EmbeddedChunk:
    embedding = (
        np.full((dim,), 1.0 / np.sqrt(dim), dtype=np.float32) if vec is None else vec
    )
    return EmbeddedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=document_name,
        document_version=1,
        tenant_id=tenant_id,
        page_number=page_number,
        text="Full-time employees receive 18 days of paid annual leave per year.",
        embedding=embedding,
        model_name=model_name,
        model_revision=model_revision,
        embedding_dimension=int(embedding.shape[0]) if embedding.ndim == 1 else 0,
        normalized=normalized,
        token_count=token_count,
        truncated=truncated,
    )


def test_get_database_url_and_require_tenant_id(monkeypatch):
    assert get_database_url("postgresql://u:p@127.0.0.1:5432/db") == "postgresql://u:p@127.0.0.1:5432/db"
    monkeypatch.setenv("DATABASE_URL", "postgresql://env:pass@127.0.0.1:5432/envdb")
    assert get_database_url() == "postgresql://env:pass@127.0.0.1:5432/envdb"
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(StorageError, match="DATABASE_URL"):
        get_database_url()

    assert require_tenant_id("  org-1 ") == "org-1"
    for bad in (None, "", "   "):
        with pytest.raises(TenantIsolationError):
            require_tenant_id(bad)


def test_validate_chunk_for_storage_rejects_invalid_vectors_and_flags():
    assert validate_chunk_for_storage(_chunk("c1")).shape == (384,)

    with pytest.raises(ValueError, match="zero magnitude"):
        validate_chunk_for_storage(_chunk("c-zero", vec=np.zeros((384,), dtype=np.float32)))

    nan_vec = np.ones((384,), dtype=np.float32)
    nan_vec[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_chunk_for_storage(_chunk("c-nan", vec=nan_vec))

    with pytest.raises(ValueError, match="L2 norm"):
        validate_chunk_for_storage(
            _chunk("c-unnorm", vec=np.full((384,), 2.0, dtype=np.float32), normalized=True)
        )

    with pytest.raises(ValueError, match="truncated"):
        validate_chunk_for_storage(_chunk("c-trunc", truncated=True))

    with pytest.raises(ValueError, match="token_count"):
        validate_chunk_for_storage(_chunk("c-tok", token_count=0))

    with pytest.raises(EmbeddingCompatibilityError, match="dimensions"):
        validate_chunk_for_storage(_chunk("c-dim", vec=np.ones((4,), dtype=np.float32)))

    with pytest.raises(EmbeddingCompatibilityError, match="model_name"):
        validate_chunk_for_storage(_chunk("c-model", model_name="   "))


def test_ingest_document_rejects_duplicates_mixed_models_and_cross_tenant_before_sql():
    conn = _FakeConnection()
    store = PgVectorStore(conn)
    doc = DocumentMetadata(
        document_id="11111111-1111-1111-1111-111111111111",
        document_version=1,
        tenant_id="tenant-a",
        document_name="hr_leave_policy.pdf",
        content_hash="abc123",
        total_pages=1,
    )
    pages = [
        PageRecord(
            "hr_leave_policy.pdf",
            1,
            1,
            "cleaned text",
            document_id=doc.document_id,
            content_hash=doc.content_hash,
            tenant_id="tenant-a",
            raw_text="raw text",
        )
    ]

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        store.ingest_document(doc, pages, [_chunk("c1"), _chunk("c1")])
    with pytest.raises(EmbeddingCompatibilityError, match="Incompatible model"):
        store.ingest_document(
            doc, pages, [_chunk("c1", model_name="m-a"), _chunk("c2", model_name="m-b")]
        )
    with pytest.raises(EmbeddingCompatibilityError, match="revision"):
        store.ingest_document(
            doc,
            pages,
            [_chunk("c1", model_revision="rev-1"), _chunk("c2", model_revision=None)],
        )
    with pytest.raises(TenantIsolationError):
        store.ingest_document(doc, pages, [_chunk("c1", tenant_id="tenant-b")])

    assert conn.cursor_obj.executed == []
    assert conn.tx_entered == 0


def test_ingest_pdf_skips_embedding_when_compatible_document_exists(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 dummy")
    content_hash = compute_file_hash(pdf)
    conn = _FakeConnection(
        rows=[("doc-id-1", 1, "tenant-a", "doc.pdf", content_hash, 2, 2)]
    )
    store = PgVectorStore(conn)

    class _FailIfCalledEmbedder:
        model_name = DEFAULT_MODEL_NAME
        model_revision = "rev-1"

        def embed_chunks(self, chunks):
            raise AssertionError("embed_chunks must NOT be called for duplicate document")

    result = store.ingest_pdf(pdf, _FailIfCalledEmbedder(), tenant_id="tenant-a")
    assert result.status == "skipped"
    assert result.reason == "already_indexed"
    assert result.document_id == "doc-id-1"
    assert result.chunk_count == 2


def test_search_similar_requires_tenant_and_verified_revision():
    rows = [("c1", "doc-1", "hr_leave_policy.pdf", 1, "tenant-a", 1, "18 days annual leave", 0.72)]
    conn = _FakeConnection(rows=rows)
    store = PgVectorStore(conn)
    query_vec = np.full((384,), 1.0 / np.sqrt(384), dtype=np.float32)

    with pytest.raises(TenantIsolationError):
        store.search_similar(
            query_vec, tenant_id="", model_name=DEFAULT_MODEL_NAME, model_revision="rev-1"
        )
    with pytest.raises(EmbeddingCompatibilityError, match="verified model_revision"):
        store.search_similar(
            query_vec, tenant_id="tenant-a", model_name=DEFAULT_MODEL_NAME, model_revision=None
        )

    results = store.search_similar(
        query_vec,
        tenant_id="tenant-a",
        model_name=DEFAULT_MODEL_NAME,
        model_revision="rev-1",
        top_k=2,
    )
    assert len(results) == 1
    assert results[0].score == pytest.approx(0.72)

    sql, params = conn.cursor_obj.executed[0]
    assert "tenant_id = %s" in sql
    assert "model_name = %s" in sql
    assert "model_revision = %s" in sql
    assert "truncated = FALSE" in sql
    assert params[1] == "tenant-a"
    assert params[3] == "rev-1"


def test_ingest_document_rejects_contradictory_metadata_and_incomplete_pages():
    conn = _FakeConnection()
    store = PgVectorStore(conn)
    doc = DocumentMetadata(
        document_id="11111111-1111-1111-1111-111111111111",
        document_version=1,
        tenant_id="tenant-a",
        document_name="hr_leave_policy.pdf",
        content_hash="abc123",
        total_pages=2,
        model_name=DEFAULT_MODEL_NAME,
        model_revision="rev-1",
    )
    p1 = PageRecord(
        "hr_leave_policy.pdf",
        1,
        2,
        "page 1",
        document_id=doc.document_id,
        content_hash=doc.content_hash,
        tenant_id="tenant-a",
        raw_text="page 1",
    )
    p2_bad_name = PageRecord(
        "other.pdf",
        2,
        2,
        "page 2",
        document_id=doc.document_id,
        content_hash=doc.content_hash,
        tenant_id="tenant-a",
        raw_text="page 2",
    )
    p2_good = PageRecord(
        "hr_leave_policy.pdf",
        2,
        2,
        "",  # blank page is valid
        document_id=doc.document_id,
        content_hash=doc.content_hash,
        tenant_id="tenant-a",
        raw_text="",
    )

    with pytest.raises(ValueError, match="Incomplete page set"):
        store.ingest_document(doc, [p1], [_chunk("c1")])
    with pytest.raises(ValueError, match="document_name"):
        store.ingest_document(doc, [p1, p2_bad_name], [_chunk("c1")])
    with pytest.raises(EmbeddingCompatibilityError, match="revisions"):
        store.ingest_document(doc, [p1, p2_good], [_chunk("c1", model_revision="rev-2")])
    with pytest.raises(ValueError, match="chunk_overlap"):
        bad_doc = DocumentMetadata(
            document_id=doc.document_id,
            document_version=1,
            tenant_id="tenant-a",
            document_name="hr_leave_policy.pdf",
            content_hash="abc123",
            total_pages=2,
            chunk_size=100,
            chunk_overlap=100,
        )
        store.ingest_document(bad_doc, [p1, p2_good], [])

    assert conn.cursor_obj.executed == []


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
        rows=[("c1", chunk.document_id, chunk.document_name, 1, "tenant-a", 1, chunk.text, 0.999999)]
    )
    comp = compare_retrieval(
        "vacation days",
        _FakeEmbedder(),
        numpy_index,
        PgVectorStore(conn),
        tenant_id="tenant-a",
        top_k=1,
    )
    assert comp.exact_rank_match is True
    assert comp.chunk_id_overlap == 1
    assert comp.max_score_diff < 1e-4


@pytest.fixture
def isolated_pg_store():
    """Create a temporary PostgreSQL schema per test and drop it cleanly on exit."""
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    schema_name = f"rag_test_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        yield conn, PgVectorStore(conn)
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.close()


@pytest.mark.postgres
def test_live_schema_migration_idempotency_and_inspection(isolated_pg_store):
    conn, _ = isolated_pg_store
    assert apply_migrations(conn, dry_run=True) == []
    assert apply_migrations(conn, dry_run=False) == []
    report = inspect_database(conn)
    assert "documents" in report.tables
    assert "document_pages" in report.tables
    assert "chunks" in report.tables
    assert "002_milestone_6_1_integrity" in report.applied_migrations
    assert report.cross_tenant_chunk_mismatches == 0


@pytest.mark.postgres
def test_live_deduplication_same_filename_and_tenant_isolation(isolated_pg_store, tmp_path):
    _, store = isolated_pg_store
    sample_dir = Path(__file__).resolve().parents[2] / "data" / "sample_documents"
    embedder = LocalEmbedder(model_name=DEFAULT_MODEL_NAME, offline_mode=True)
    hr_pdf = sample_dir / "hr_leave_policy.pdf"

    # Case A: Same PDF twice under Tenant A -> second run skips embedding completely.
    first = store.ingest_pdf(hr_pdf, embedder, tenant_id="tenant-a")
    assert first.status == "indexed"
    assert store.count_documents(tenant_id="tenant-a") == 1
    assert store.count_pages(tenant_id="tenant-a") == 2
    assert store.count_chunks(tenant_id="tenant-a") == 2

    class _NoEmbedder:
        model_name = embedder.model_name
        model_revision = embedder.model_revision

        def embed_chunks(self, chunks):
            raise AssertionError("Duplicate ingestion must not call embed_chunks")

    second = store.ingest_pdf(hr_pdf, _NoEmbedder(), tenant_id="tenant-a")
    assert second.status == "skipped"
    assert second.document_id == first.document_id
    assert store.count_documents(tenant_id="tenant-a") == 1
    assert store.count_chunks(tenant_id="tenant-a") == 2

    # Case E: Changed chunking config under Tenant A -> re-indexes.
    reindexed = store.ingest_pdf(hr_pdf, embedder, tenant_id="tenant-a", size=80, overlap=20)
    assert reindexed.status == "indexed"
    assert store.count_documents(tenant_id="tenant-a") == 2

    # Case B: Different content with same filename under Tenant A -> stored independently.
    same_name_pdf = tmp_path / "hr_leave_policy.pdf"
    same_name_pdf.write_bytes((sample_dir / "finance_expense_policy.pdf").read_bytes())
    case_b = store.ingest_pdf(same_name_pdf, embedder, tenant_id="tenant-a")
    assert case_b.status == "indexed"
    assert case_b.document_id != first.document_id

    # Case C: Identical PDF content under Tenant B -> stored independently and isolated.
    tenant_b = store.ingest_pdf(hr_pdf, embedder, tenant_id="tenant-b")
    assert tenant_b.status == "indexed"
    assert tenant_b.document_id != first.document_id

    q_vec = embedder.embed_query("How many annual leave days do employees receive?")
    hits_b = store.search_similar(
        q_vec,
        tenant_id="tenant-b",
        model_name=embedder.model_name,
        model_revision=embedder.model_revision,
        top_k=5,
    )
    assert hits_b and all(h.tenant_id == "tenant-b" for h in hits_b)
    assert all(h.document_id == tenant_b.document_id for h in hits_b)


@pytest.mark.postgres
def test_live_cross_tenant_fk_rejection_and_atomic_rollback(isolated_pg_store):
    conn, store = isolated_pg_store
    doc_id = str(uuid.uuid4())
    doc = DocumentMetadata(
        document_id=doc_id,
        document_version=1,
        tenant_id="tenant-a",
        document_name="policy.pdf",
        content_hash="hash-atomic-1",
        total_pages=1,
        model_name=DEFAULT_MODEL_NAME,
        model_revision="rev-1",
    )
    page = PageRecord(
        "policy.pdf", 1, 1, "cleaned", document_id=doc_id, content_hash="hash-atomic-1", tenant_id="tenant-a", raw_text="raw"
    )
    good_chunk = _chunk(
        "atomic:v1:p1:c1", document_id=doc_id, document_name="policy.pdf", tenant_id="tenant-a"
    )
    bad_chunk = _chunk(
        "atomic:v1:p1:c2",
        document_id=doc_id,
        document_name="policy.pdf",
        tenant_id="tenant-a",
        page_number=99,
    )

    # Atomic rollback: chunk references missing page 99 -> whole document must roll back.
    with pytest.raises(ValueError, match="missing page"):
        store.ingest_document(doc, [page], [good_chunk, bad_chunk])
    assert store.count_documents(tenant_id="tenant-a") == 0

    # Real DB-level FK rollback test: insert doc + page then force invalid FK on chunk.
    with pytest.raises(Exception):
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (tenant_id, document_id, document_version, document_name, content_hash, total_pages, model_name, model_revision)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    ("tenant-a", doc_id, 1, "policy.pdf", "hash-fk-test", 1, DEFAULT_MODEL_NAME, "rev-1"),
                )
                cur.execute(
                    """
                    INSERT INTO document_pages (tenant_id, document_id, document_version, page_number, raw_text, cleaned_text)
                    VALUES (%s, %s, %s, %s, %s, %s);
                    """,
                    ("tenant-a", doc_id, 1, 1, "raw", "cleaned"),
                )
                vec_lit = "[" + ",".join(f"{float(v):.8g}" for v in good_chunk.embedding) + "]"
                cur.execute(
                    """
                    INSERT INTO chunks (chunk_id, tenant_id, document_id, document_version, document_name, page_number, text, model_name, model_revision, embedding_dimension, normalized, truncated, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector);
                    """,
                    ("cross-tenant-chunk", "tenant-b", doc_id, 1, "policy.pdf", 1, "bad", DEFAULT_MODEL_NAME, "rev-1", 384, True, False, vec_lit),
                )

    assert store.count_documents(tenant_id="tenant-a") == 0
    assert store.count_pages(tenant_id="tenant-a") == 0
    assert store.count_chunks(tenant_id="tenant-b") == 0

    # Subsequent valid ingestion succeeds cleanly on the same connection.
    res = store.ingest_document(doc, [page], [good_chunk])
    assert res.status == "indexed"
    assert store.count_documents(tenant_id="tenant-a") == 1
    assert store.count_chunks(tenant_id="tenant-a") == 1


@pytest.mark.postgres
def test_live_numpy_vs_pgvector_parity_and_truncated_db_check(isolated_pg_store):
    conn, store = isolated_pg_store
    sample_dir = Path(__file__).resolve().parents[2] / "data" / "sample_documents"
    embedder = LocalEmbedder(model_name=DEFAULT_MODEL_NAME, offline_mode=True)

    for pdf_path in sorted(sample_dir.glob("*.pdf")):
        store.ingest_pdf(pdf_path, embedder, tenant_id="parity-tenant")

    index = store.load_tenant_index(
        tenant_id="parity-tenant",
        model_name=embedder.model_name,
        model_revision=embedder.model_revision,
    )
    comp = compare_retrieval(
        "How many vacation days do employees receive?",
        embedder,
        index,
        store,
        tenant_id="parity-tenant",
        top_k=3,
    )
    assert comp.exact_rank_match is True
    assert comp.chunk_id_overlap == 3
    assert comp.max_score_diff < 1e-4

    # DB-level CHECK constraint rejects truncated=TRUE even if Python validator is bypassed.
    doc_id = index.chunks[0].document_id
    vec_lit = "[" + ",".join(f"{float(v):.8g}" for v in index.chunks[0].embedding) + "]"
    with pytest.raises(Exception):
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO chunks (chunk_id, tenant_id, document_id, document_version, document_name, page_number, text, model_name, model_revision, embedding_dimension, normalized, truncated, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector);
                """,
                ("db-trunc-test", "parity-tenant", doc_id, 1, "hr.pdf", 1, "t", embedder.model_name, embedder.model_revision, 384, True, True, vec_lit),
            )


@pytest.mark.postgres
def test_live_same_tenant_chunk_id_collision_is_rejected(isolated_pg_store):
    _, store = isolated_pg_store
    doc1_id = str(uuid.uuid4())
    doc2_id = str(uuid.uuid4())
    doc1 = DocumentMetadata(
        document_id=doc1_id,
        document_version=1,
        tenant_id="tenant-a",
        document_name="doc1.pdf",
        content_hash="hash-doc-1",
        total_pages=1,
        model_name=DEFAULT_MODEL_NAME,
        model_revision="rev-1",
    )
    page1 = PageRecord(
        "doc1.pdf", 1, 1, "doc 1 text", document_id=doc1_id, content_hash="hash-doc-1", tenant_id="tenant-a", raw_text="doc 1 text"
    )
    chunk1 = _chunk("shared-chunk-id", document_id=doc1_id, document_name="doc1.pdf", tenant_id="tenant-a")
    assert store.ingest_document(doc1, [page1], [chunk1]).status == "indexed"

    # A second different document under the SAME tenant reusing "shared-chunk-id" must fail.
    doc2 = DocumentMetadata(
        document_id=doc2_id,
        document_version=1,
        tenant_id="tenant-a",
        document_name="doc2.pdf",
        content_hash="hash-doc-2",
        total_pages=1,
        model_name=DEFAULT_MODEL_NAME,
        model_revision="rev-1",
    )
    page2 = PageRecord(
        "doc2.pdf", 1, 1, "doc 2 text", document_id=doc2_id, content_hash="hash-doc-2", tenant_id="tenant-a", raw_text="doc 2 text"
    )
    chunk2 = _chunk("shared-chunk-id", document_id=doc2_id, document_name="doc2.pdf", tenant_id="tenant-a")
    with pytest.raises(ChunkConflictError, match="collision"):
        store.ingest_document(doc2, [page2], [chunk2])

    # Original document/chunk remain intact and doc2 was rolled back cleanly.
    assert store.count_documents(tenant_id="tenant-a") == 1
    assert store.count_chunks(tenant_id="tenant-a") == 1


@pytest.mark.postgres
def test_live_legacy_milestone_6_migration_and_provenance():
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    schema_name = f"rag_legacy_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
            # Representative Milestone 6 schema (no document_pages, no text_source).
            cur.execute(
                """
                CREATE TABLE documents (
                    document_id UUID NOT NULL,
                    document_version INTEGER NOT NULL,
                    tenant_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    total_pages INTEGER NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (document_id, document_version)
                );
                CREATE TABLE chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id UUID NOT NULL,
                    document_version INTEGER NOT NULL,
                    tenant_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_revision TEXT,
                    embedding_dimension INTEGER NOT NULL,
                    normalized BOOLEAN NOT NULL DEFAULT TRUE,
                    token_count INTEGER,
                    embedding vector(384) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    FOREIGN KEY (document_id, document_version)
                        REFERENCES documents (document_id, document_version)
                        ON DELETE CASCADE
                );
                """
            )
            doc_id = str(uuid.uuid4())
            vec_lit = "[" + ",".join(["0.05"] * 384) + "]"
            cur.execute(
                "INSERT INTO documents (document_id, document_version, tenant_id, document_name, content_hash, total_pages) "
                "VALUES (%s, 1, 'legacy-tenant', 'old.pdf', 'old-hash', 1);",
                (doc_id,),
            )
            cur.execute(
                "INSERT INTO chunks (chunk_id, document_id, document_version, tenant_id, document_name, page_number, text, model_name, model_revision, embedding_dimension, normalized, embedding) "
                "VALUES ('old:c1', %s, 1, 'legacy-tenant', 'old.pdf', 1, 'legacy text', %s, NULL, 384, TRUE, %s::vector);",
                (doc_id, DEFAULT_MODEL_NAME, vec_lit),
            )

        assert apply_migrations(conn, dry_run=True) == [
            "002_milestone_6_1_integrity",
            "003_milestone_6_1_provenance",
            "004_milestone_8_unified_sources",
            "005_milestone_12_chunking_config",
            "006_phase_2_1_integrity",
            "007_phase_3_1_corpus_revisions",
            "008_phase_6_security_and_rls",
            "009_phase_6_1_security_hardening",
            "010_phase_6_1_external_identities_pk",
            "011_phase_7_conversations_and_jobs",
            "012_phase_7_1_application_security_hardening",
            "013_phase_8_ownership_closure",
            "014_phase_8_1_exact_job_ownership",
            "015_phase_9_trusted_doc_claims",
        ]
        applied = apply_migrations(conn, dry_run=False)
        assert applied == [
            "002_milestone_6_1_integrity",
            "003_milestone_6_1_provenance",
            "004_milestone_8_unified_sources",
            "005_milestone_12_chunking_config",
            "006_phase_2_1_integrity",
            "007_phase_3_1_corpus_revisions",
            "008_phase_6_security_and_rls",
            "009_phase_6_1_security_hardening",
            "010_phase_6_1_external_identities_pk",
            "011_phase_7_conversations_and_jobs",
            "012_phase_7_1_application_security_hardening",
            "013_phase_8_ownership_closure",
            "014_phase_8_1_exact_job_ownership",
            "015_phase_9_trusted_doc_claims",
        ]
        # Second apply is a no-op.
        assert apply_migrations(conn, dry_run=False) == []

        with conn.cursor() as cur:
            cur.execute("SELECT text_source FROM document_pages WHERE tenant_id = 'legacy-tenant';")
            assert cur.fetchone()[0] == "reconstructed_legacy_chunks"
            cur.execute("SELECT COUNT(*) FROM chunks WHERE tenant_id = 'legacy-tenant';")
            assert int(cur.fetchone()[0]) == 1

        # Verify rollback when migration sees duplicate documents under same tenant+hash+config.
        dup_schema = f"rag_dup_{uuid.uuid4().hex[:12]}"
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{dup_schema}";')
            cur.execute(f'SET search_path TO "{dup_schema}", public;')
            cur.execute(
                """
                CREATE TABLE documents (
                    document_id UUID NOT NULL,
                    document_version INTEGER NOT NULL,
                    tenant_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    total_pages INTEGER NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (document_id, document_version)
                );
                CREATE TABLE chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id UUID NOT NULL,
                    document_version INTEGER NOT NULL,
                    tenant_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_revision TEXT,
                    embedding_dimension INTEGER NOT NULL,
                    normalized BOOLEAN NOT NULL DEFAULT TRUE,
                    token_count INTEGER,
                    embedding vector(384) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                "INSERT INTO documents (document_id, document_version, tenant_id, document_name, content_hash, total_pages) "
                "VALUES (%s, 1, 't', 'a.pdf', 'same-hash', 1), (%s, 1, 't', 'b.pdf', 'same-hash', 1);",
                (str(uuid.uuid4()), str(uuid.uuid4())),
            )
        with pytest.raises(MigrationError, match="duplicate"):
            apply_migrations(conn, dry_run=False)
        report = inspect_database(conn)
        assert "document_pages" not in report.tables
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{dup_schema}" CASCADE;')
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.close()
