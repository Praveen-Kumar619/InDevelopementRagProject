"""PostgreSQL + pgvector storage with atomic ingestion, dedup, and tenant scoping."""

import argparse
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.embeddings.embedder import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL_NAME,
    EmbeddedChunk,
    LocalEmbedder,
    assert_models_compatible,
    validate_embedding_vector,
)
from app.ingestion.chunker import DEFAULT_OVERLAP, DEFAULT_SIZE, chunk_pages
from app.ingestion.pdf_loader import PageRecord, compute_file_hash, extract_pages
from app.ingestion.text_cleaner import clean_pages
from app.retrieval.vector_search import (
    DEMO_QUERIES,
    EVAL_QUERIES,
    EmbeddingCompatibilityError,
    SearchResult,
    VectorIndex,
    build_vector_index,
    compute_ranking_metrics,
    search_index,
)

DEFAULT_EMBEDDING_DIMENSION = 384
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class StorageError(Exception):
    """Raised when persistent vector storage configuration or operations fail."""


class TenantIsolationError(ValueError):
    """Raised when a tenant identifier is missing or a cross-tenant write is attempted."""


@dataclass(frozen=True)
class DocumentMetadata:
    """Logical document identity, content hash, and index configuration."""

    document_id: str
    document_version: int
    tenant_id: str
    document_name: str
    content_hash: str
    total_pages: int
    chunk_size: int = DEFAULT_SIZE
    chunk_overlap: int = DEFAULT_OVERLAP
    model_name: str | None = None
    model_revision: str | None = None


@dataclass(frozen=True)
class IngestResult:
    """Outcome of an idempotent document ingestion call."""

    status: str  # "indexed" or "skipped"
    document_id: str
    document_version: int
    tenant_id: str
    document_name: str
    content_hash: str
    page_count: int
    chunk_count: int
    reason: str | None = None


@dataclass(frozen=True)
class RetrievalComparison:
    """Side-by-side comparison between in-memory NumPy and pgvector retrieval."""

    query: str
    exact_rank_match: bool
    chunk_id_overlap: int
    max_score_diff: float
    numpy_results: tuple[SearchResult, ...]
    pgvector_results: tuple[SearchResult, ...]


def require_tenant_id(tenant_id: str | None) -> str:
    """Validate and return a non-empty tenant identifier."""
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise TenantIsolationError(
            "A non-empty tenant_id is required for all storage and retrieval operations."
        )
    return tenant_id.strip()


def get_database_url(explicit_url: str | None = None) -> str:
    """Resolve the PostgreSQL connection string from argument or DATABASE_URL."""
    url = explicit_url if explicit_url is not None else os.environ.get("DATABASE_URL")
    if not url or not url.strip():
        raise StorageError(
            "DATABASE_URL is not set. Provide --database-url or set DATABASE_URL "
            "(see .env.example for the local docker-compose default)."
        )
    return url.strip()


def validate_chunk_for_storage(
    chunk: EmbeddedChunk,
    *,
    expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
) -> np.ndarray:
    """Validate identity, model metadata, truncation status, and vector integrity."""
    if not chunk.chunk_id.strip():
        raise ValueError("chunk_id must be non-empty.")
    if not chunk.document_id.strip():
        raise ValueError(f"Chunk '{chunk.chunk_id}' is missing document_id.")
    require_tenant_id(chunk.tenant_id)
    if not chunk.model_name.strip():
        raise EmbeddingCompatibilityError(
            f"Chunk '{chunk.chunk_id}' is missing embedding model_name."
        )
    if chunk.document_version < 1:
        raise ValueError(f"Chunk '{chunk.chunk_id}' has invalid document_version.")
    if chunk.page_number < 1:
        raise ValueError(f"Chunk '{chunk.chunk_id}' has invalid page_number.")
    if chunk.truncated:
        raise ValueError(
            f"Chunk '{chunk.chunk_id}' is marked truncated=True and cannot be stored."
        )
    if chunk.token_count is not None and chunk.token_count < 1:
        raise ValueError(
            f"Chunk '{chunk.chunk_id}' has invalid token_count={chunk.token_count}."
        )
    if chunk.embedding_dimension not in (0, expected_dimension):
        raise EmbeddingCompatibilityError(
            f"Chunk '{chunk.chunk_id}' metadata reports {chunk.embedding_dimension} dims; "
            f"schema expects {expected_dimension}."
        )
    return validate_embedding_vector(
        chunk.embedding,
        expected_dimension=expected_dimension,
        normalized=chunk.normalized,
        label=f"Embedding for chunk '{chunk.chunk_id}'",
    )


def _format_vector_literal(vector: np.ndarray) -> str:
    """Format a 1D float32 vector as a pgvector SQL literal like '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(v):.8g}" for v in vector) + "]"


def _document_from_pages(
    pages: Sequence[PageRecord],
    *,
    chunk_size: int = DEFAULT_SIZE,
    chunk_overlap: int = DEFAULT_OVERLAP,
    model_name: str | None = None,
    model_revision: str | None = None,
) -> DocumentMetadata:
    """Build one DocumentMetadata record from a single file's extracted pages."""
    if not pages:
        raise ValueError("Cannot build DocumentMetadata from an empty page list.")
    first = pages[0]
    if not first.document_id or not first.document_id.strip():
        raise ValueError("PageRecord must have a non-empty document_id.")
    return DocumentMetadata(
        document_id=first.document_id,
        document_version=first.document_version,
        tenant_id=require_tenant_id(first.tenant_id),
        document_name=first.document_name,
        content_hash=first.content_hash,
        total_pages=first.total_pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        model_name=model_name,
        model_revision=model_revision,
    )


def connect_pgvector(database_url: str) -> Any:
    """Open a psycopg connection to PostgreSQL with pgvector registered."""
    try:
        import psycopg
        from pgvector.psycopg import register_vector
    except ImportError as error:
        raise StorageError(
            "Missing PostgreSQL dependencies. Install psycopg[binary] and pgvector "
            "from backend/requirements.txt."
        ) from error

    try:
        conn = psycopg.connect(database_url)
    except Exception as error:
        raise StorageError(f"Could not connect to PostgreSQL: {error}") from error

    try:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        register_vector(conn)
        # Psycopg 3 best practice: autocommit prevents read SELECTs from turning
        # subsequent `with conn.transaction():` blocks into uncommitted savepoints.
        conn.autocommit = True
    except Exception as error:
        conn.close()
        raise StorageError(
            f"Connected to PostgreSQL but could not enable/register pgvector: {error}"
        ) from error
    return conn


def _is_unique_violation(error: Exception) -> bool:
    sqlstate = getattr(error, "sqlstate", None)
    return sqlstate == "23505" or error.__class__.__name__ == "UniqueViolation"


class PgVectorStore:
    """Explicit PostgreSQL + pgvector store with atomic writes and tenant scoping."""

    def __init__(
        self,
        connection: Any,
        *,
        expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    ) -> None:
        if expected_dimension < 1:
            raise ValueError("expected_dimension must be >= 1.")
        self._conn = connection
        self.expected_dimension = expected_dimension

    def initialize_schema(self, schema_path: Path = SCHEMA_PATH) -> None:
        """Apply schema.sql idempotently."""
        sql = schema_path.read_text(encoding="utf-8")
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.execute(sql)

    def _validate_chunk_batch(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
        *,
        tenant_id: str | None = None,
        document_id: str | None = None,
        document_version: int | None = None,
    ) -> list[tuple[EmbeddedChunk, np.ndarray]]:
        """Validate uniqueness, tenant/document matching, model compatibility, and vectors."""
        validated: list[tuple[EmbeddedChunk, np.ndarray]] = []
        seen_chunk_ids: set[str] = set()
        first_model = embedded_chunks[0].model_name
        first_revision = embedded_chunks[0].model_revision
        first_normalized = embedded_chunks[0].normalized

        for chunk in embedded_chunks:
            if chunk.chunk_id in seen_chunk_ids:
                raise ValueError(
                    f"Duplicate chunk_id '{chunk.chunk_id}' detected inside insertion batch."
                )
            seen_chunk_ids.add(chunk.chunk_id)

            vec = validate_chunk_for_storage(
                chunk, expected_dimension=self.expected_dimension
            )
            if tenant_id is not None and chunk.tenant_id != tenant_id:
                raise TenantIsolationError(
                    f"Chunk '{chunk.chunk_id}' belongs to tenant '{chunk.tenant_id}', "
                    f"expected '{tenant_id}'."
                )
            if document_id is not None and chunk.document_id != document_id:
                raise ValueError(
                    f"Chunk '{chunk.chunk_id}' belongs to document '{chunk.document_id}', "
                    f"expected '{document_id}'."
                )
            if document_version is not None and chunk.document_version != document_version:
                raise ValueError(
                    f"Chunk '{chunk.chunk_id}' belongs to version {chunk.document_version}, "
                    f"expected {document_version}."
                )
            assert_models_compatible(
                first_model,
                first_revision,
                chunk.model_name,
                chunk.model_revision,
                context=f"storage batch chunk '{chunk.chunk_id}'",
            )
            if chunk.normalized != first_normalized:
                raise EmbeddingCompatibilityError(
                    f"Cannot mix normalized={first_normalized} and normalized={chunk.normalized} "
                    f"embeddings in one batch (chunk '{chunk.chunk_id}')."
                )
            validated.append((chunk, vec))
        return validated

    def find_indexed_document(
        self,
        *,
        tenant_id: str,
        content_hash: str,
        model_name: str,
        model_revision: str | None,
        chunk_size: int = DEFAULT_SIZE,
        chunk_overlap: int = DEFAULT_OVERLAP,
    ) -> IngestResult | None:
        """Check whether an identical compatible document is already indexed for this tenant."""
        tenant = require_tenant_id(tenant_id)
        if not content_hash.strip():
            raise ValueError("content_hash must be non-empty.")

        sql = """
            SELECT
                d.document_id::text,
                d.document_version,
                d.tenant_id,
                d.document_name,
                d.content_hash,
                d.total_pages,
                (
                    SELECT COUNT(*)
                    FROM chunks c
                    WHERE c.tenant_id = d.tenant_id
                      AND c.document_id = d.document_id
                      AND c.document_version = d.document_version
                ) AS chunk_count
            FROM documents d
            WHERE d.tenant_id = %s
              AND d.content_hash = %s
              AND d.model_name = %s
              AND d.model_revision IS NOT DISTINCT FROM %s
              AND d.chunk_size = %s
              AND d.chunk_overlap = %s
            ORDER BY d.document_version DESC
            LIMIT 1;
        """
        with self._conn.cursor() as cur:
            cur.execute(
                sql,
                (tenant, content_hash, model_name, model_revision, chunk_size, chunk_overlap),
            )
            row = cur.fetchone()

        if row is None:
            return None
        return IngestResult(
            status="skipped",
            document_id=row[0],
            document_version=int(row[1]),
            tenant_id=row[2],
            document_name=row[3],
            content_hash=row[4],
            page_count=int(row[5]),
            chunk_count=int(row[6]),
            reason="already_indexed",
        )

    def ingest_document(
        self,
        doc: DocumentMetadata,
        pages: Sequence[PageRecord],
        embedded_chunks: Sequence[EmbeddedChunk],
    ) -> IngestResult:
        """Atomically persist document, source pages, and chunks in one transaction.

        Rolls back the entire operation if any validation or DB error occurs.
        """
        tenant = require_tenant_id(doc.tenant_id)
        if doc.document_version < 1 or doc.total_pages < 1:
            raise ValueError("document_version and total_pages must be >= 1.")
        if not doc.document_id.strip() or not doc.content_hash.strip():
            raise ValueError("document_id and content_hash must be non-empty.")
        if not pages:
            raise ValueError("Cannot ingest a document with zero pages.")

        # Validate all pages & embeddings BEFORE opening the write transaction.
        page_numbers: set[int] = set()
        for page in pages:
            if page.tenant_id != tenant:
                raise TenantIsolationError(
                    f"Page {page.page_number} tenant '{page.tenant_id}' != '{tenant}'."
                )
            if page.document_id != doc.document_id or page.document_version != doc.document_version:
                raise ValueError(
                    f"Page {page.page_number} identity does not match DocumentMetadata."
                )
            if page.page_number in page_numbers:
                raise ValueError(f"Duplicate page_number {page.page_number} in document.")
            page_numbers.add(page.page_number)

        validated_chunks = (
            self._validate_chunk_batch(
                embedded_chunks,
                tenant_id=tenant,
                document_id=doc.document_id,
                document_version=doc.document_version,
            )
            if embedded_chunks
            else []
        )
        for chunk, _ in validated_chunks:
            if chunk.page_number not in page_numbers:
                raise ValueError(
                    f"Chunk '{chunk.chunk_id}' references missing page {chunk.page_number}."
                )

        model_name = doc.model_name or (validated_chunks[0][0].model_name if validated_chunks else None)
        model_revision = (
            doc.model_revision
            if doc.model_revision is not None
            else (validated_chunks[0][0].model_revision if validated_chunks else None)
        )

        doc_sql = """
            INSERT INTO documents (
                tenant_id, document_id, document_version, document_name, content_hash,
                total_pages, chunk_size, chunk_overlap, model_name, model_revision
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
        """
        page_sql = """
            INSERT INTO document_pages (
                tenant_id, document_id, document_version, page_number, raw_text, cleaned_text
            )
            VALUES (%s, %s, %s, %s, %s, %s);
        """
        chunk_sql = """
            INSERT INTO chunks (
                chunk_id, tenant_id, document_id, document_version, document_name,
                page_number, text, model_name, model_revision, embedding_dimension,
                normalized, token_count, truncated, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (chunk_id) DO UPDATE SET
                document_name = EXCLUDED.document_name,
                text = EXCLUDED.text,
                model_name = EXCLUDED.model_name,
                model_revision = EXCLUDED.model_revision,
                embedding_dimension = EXCLUDED.embedding_dimension,
                normalized = EXCLUDED.normalized,
                token_count = EXCLUDED.token_count,
                truncated = EXCLUDED.truncated,
                embedding = EXCLUDED.embedding
            WHERE chunks.tenant_id = EXCLUDED.tenant_id;
        """

        try:
            with self._conn.transaction():
                with self._conn.cursor() as cur:
                    cur.execute(
                        doc_sql,
                        (
                            tenant,
                            doc.document_id,
                            doc.document_version,
                            doc.document_name,
                            doc.content_hash,
                            doc.total_pages,
                            doc.chunk_size,
                            doc.chunk_overlap,
                            model_name,
                            model_revision,
                        ),
                    )
                    for page in pages:
                        raw_text = page.raw_text if page.raw_text is not None else page.text
                        cur.execute(
                            page_sql,
                            (
                                tenant,
                                doc.document_id,
                                doc.document_version,
                                page.page_number,
                                raw_text,
                                page.text,
                            ),
                        )
                    for chunk, vec in validated_chunks:
                        cur.execute(
                            chunk_sql,
                            (
                                chunk.chunk_id,
                                tenant,
                                chunk.document_id,
                                chunk.document_version,
                                chunk.document_name,
                                chunk.page_number,
                                chunk.text,
                                chunk.model_name,
                                chunk.model_revision,
                                self.expected_dimension,
                                chunk.normalized,
                                chunk.token_count,
                                False,
                                _format_vector_literal(vec),
                            ),
                        )
                        if hasattr(cur, "rowcount") and cur.rowcount == 0:
                            raise TenantIsolationError(
                                f"Chunk ID '{chunk.chunk_id}' already belongs to another tenant."
                            )
        except Exception as error:
            if _is_unique_violation(error) and model_name is not None:
                existing = self.find_indexed_document(
                    tenant_id=tenant,
                    content_hash=doc.content_hash,
                    model_name=model_name,
                    model_revision=model_revision,
                    chunk_size=doc.chunk_size,
                    chunk_overlap=doc.chunk_overlap,
                )
                if existing is not None:
                    return existing
            raise

        return IngestResult(
            status="indexed",
            document_id=doc.document_id,
            document_version=doc.document_version,
            tenant_id=tenant,
            document_name=doc.document_name,
            content_hash=doc.content_hash,
            page_count=len(pages),
            chunk_count=len(validated_chunks),
        )

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        embedder: LocalEmbedder,
        *,
        tenant_id: str,
        size: int = DEFAULT_SIZE,
        overlap: int = DEFAULT_OVERLAP,
    ) -> IngestResult:
        """Idempotently ingest a PDF: hash first, skip embedding if already indexed."""
        tenant = require_tenant_id(tenant_id)
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"No such file: {path}")

        content_hash = compute_file_hash(path)
        revision = embedder.model_revision
        existing = self.find_indexed_document(
            tenant_id=tenant,
            content_hash=content_hash,
            model_name=embedder.model_name,
            model_revision=revision,
            chunk_size=size,
            chunk_overlap=overlap,
        )
        if existing is not None:
            return existing

        # Expensive extraction, chunking, and embedding happen OUTSIDE any DB transaction.
        pages = clean_pages(extract_pages(path, tenant_id=tenant))
        chunks = chunk_pages(pages, size=size, overlap=overlap)
        embedded = embedder.embed_chunks(chunks)
        doc = _document_from_pages(
            pages,
            chunk_size=size,
            chunk_overlap=overlap,
            model_name=embedder.model_name,
            model_revision=revision,
        )
        return self.ingest_document(doc, pages, embedded)

    def search_similar(
        self,
        query_vector: np.ndarray,
        *,
        tenant_id: str,
        model_name: str,
        model_revision: str | None,
        top_k: int = 3,
    ) -> list[SearchResult]:
        """Run tenant-scoped, revision-compatible exact pgvector cosine similarity search.

        Requires a non-empty `tenant_id` and matches `model_revision` conservatively
        using `IS NOT DISTINCT FROM` so known revisions never mix with unknown or
        different revisions.
        """
        tenant = require_tenant_id(tenant_id)
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not model_name or not model_name.strip():
            raise EmbeddingCompatibilityError("model_name must be non-empty.")

        query = validate_embedding_vector(
            query_vector,
            expected_dimension=self.expected_dimension,
            normalized=False,  # cosine distance <=> handles arbitrary non-zero norms
            label="query_vector",
        )
        literal = _format_vector_literal(query)
        sql = """
            SELECT
                chunk_id,
                document_id::text,
                document_name,
                document_version,
                tenant_id,
                page_number,
                text,
                1 - (embedding <=> %s::vector) AS similarity
            FROM chunks
            WHERE tenant_id = %s
              AND model_name = %s
              AND model_revision IS NOT DISTINCT FROM %s
              AND truncated = FALSE
            ORDER BY embedding <=> %s::vector ASC, chunk_id ASC
            LIMIT %s;
        """
        params: list[Any] = [literal, tenant, model_name.strip(), model_revision, literal, top_k]
        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        return [
            SearchResult(
                rank=rank,
                score=float(row[7]),
                chunk_id=row[0],
                document_id=row[1],
                document_name=row[2],
                document_version=int(row[3]),
                tenant_id=row[4],
                page_number=int(row[5]),
                text=row[6],
            )
            for rank, row in enumerate(rows, start=1)
        ]

    def load_tenant_index(
        self,
        *,
        tenant_id: str,
        model_name: str,
        model_revision: str | None,
    ) -> VectorIndex:
        """Load one tenant's compatible stored chunks into an immutable NumPy VectorIndex."""
        tenant = require_tenant_id(tenant_id)
        sql = """
            SELECT
                chunk_id,
                document_id::text,
                document_name,
                document_version,
                tenant_id,
                page_number,
                text,
                model_name,
                model_revision,
                embedding_dimension,
                normalized,
                token_count,
                truncated,
                embedding
            FROM chunks
            WHERE tenant_id = %s
              AND model_name = %s
              AND model_revision IS NOT DISTINCT FROM %s
            ORDER BY chunk_id ASC;
        """
        with self._conn.cursor() as cur:
            cur.execute(sql, (tenant, model_name, model_revision))
            rows = cur.fetchall()

        if not rows:
            raise ValueError(
                f"No stored chunks found for tenant='{tenant}', model='{model_name}', "
                f"revision='{model_revision or 'unknown'}'."
            )
        chunks = [
            EmbeddedChunk(
                chunk_id=row[0],
                document_id=row[1],
                document_name=row[2],
                document_version=int(row[3]),
                tenant_id=row[4],
                page_number=int(row[5]),
                text=row[6],
                embedding=np.asarray(row[13], dtype=np.float32),
                model_name=row[7],
                model_revision=row[8],
                embedding_dimension=int(row[9]),
                normalized=bool(row[10]),
                token_count=int(row[11]) if row[11] is not None else None,
                truncated=bool(row[12]),
            )
            for row in rows
        ]
        return build_vector_index(chunks)

    def list_documents(self, *, tenant_id: str) -> list[DocumentMetadata]:
        """List logical documents belonging strictly to `tenant_id`."""
        tenant = require_tenant_id(tenant_id)
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    document_id::text, document_version, tenant_id, document_name,
                    content_hash, total_pages, chunk_size, chunk_overlap,
                    model_name, model_revision
                FROM documents
                WHERE tenant_id = %s
                ORDER BY document_name ASC, document_version ASC;
                """,
                (tenant,),
            )
            rows = cur.fetchall()
        return [
            DocumentMetadata(
                document_id=row[0],
                document_version=int(row[1]),
                tenant_id=row[2],
                document_name=row[3],
                content_hash=row[4],
                total_pages=int(row[5]),
                chunk_size=int(row[6]),
                chunk_overlap=int(row[7]),
                model_name=row[8],
                model_revision=row[9],
            )
            for row in rows
        ]

    def count_documents(self, *, tenant_id: str) -> int:
        tenant = require_tenant_id(tenant_id)
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents WHERE tenant_id = %s;", (tenant,))
            return int(cur.fetchone()[0])

    def count_pages(self, *, tenant_id: str) -> int:
        tenant = require_tenant_id(tenant_id)
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM document_pages WHERE tenant_id = %s;", (tenant,))
            return int(cur.fetchone()[0])

    def count_chunks(self, *, tenant_id: str) -> int:
        tenant = require_tenant_id(tenant_id)
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks WHERE tenant_id = %s;", (tenant,))
            return int(cur.fetchone()[0])


def compare_retrieval(
    query: str,
    embedder: LocalEmbedder,
    numpy_index: VectorIndex,
    store: PgVectorStore,
    *,
    tenant_id: str,
    top_k: int = 3,
) -> RetrievalComparison:
    """Compare tenant-scoped NumPy cosine ranking vs pgvector cosine ranking."""
    tenant = require_tenant_id(tenant_id)
    query_vector = embedder.embed_query(query)
    np_results = tuple(
        search_index(
            query_vector,
            numpy_index,
            top_k=top_k,
            query_model_name=embedder.model_name,
            query_model_revision=embedder.model_revision,
        )
    )
    pg_results = tuple(
        store.search_similar(
            query_vector,
            tenant_id=tenant,
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
            top_k=top_k,
        )
    )

    np_ids = [r.chunk_id for r in np_results]
    pg_ids = [r.chunk_id for r in pg_results]
    pg_score_map = {r.chunk_id: r.score for r in pg_results}
    diffs = [
        abs(r.score - pg_score_map[r.chunk_id])
        for r in np_results
        if r.chunk_id in pg_score_map
    ]
    return RetrievalComparison(
        query=query,
        exact_rank_match=np_ids == pg_ids,
        chunk_id_overlap=len(set(np_ids) & set(pg_ids)),
        max_score_diff=max(diffs) if diffs else 0.0,
        numpy_results=np_results,
        pgvector_results=pg_results,
    )


def main() -> None:
    """CLI for schema init, idempotent ingest, tenant-scoped query, and NumPy parity."""
    parser = argparse.ArgumentParser(description="PostgreSQL + pgvector store CLI.")
    parser.add_argument("--database-url", help="PostgreSQL URL (defaults to DATABASE_URL).")
    parser.add_argument("--init", action="store_true", help="Apply schema.sql idempotently.")
    parser.add_argument("--ingest", type=Path, help="Idempotently ingest PDFs from a folder.")
    parser.add_argument("--compare", type=Path, help="Compare stored pgvector vs NumPy retrieval.")
    parser.add_argument("--query", help="Run a tenant-scoped similarity query.")
    parser.add_argument("--list", action="store_true", help="List documents for --tenant-id.")
    parser.add_argument("--tenant-id", required=True, help="Required tenant identifier.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--offline", action="store_true", help="Load model from local cache only.")
    args = parser.parse_args()

    tenant = require_tenant_id(args.tenant_id)
    conn = connect_pgvector(get_database_url(args.database_url))
    try:
        store = PgVectorStore(conn)
        if args.init:
            store.initialize_schema()
            print("Schema initialized.")

        if args.list:
            docs = store.list_documents(tenant_id=tenant)
            print(
                f"Tenant '{tenant}': {len(docs)} doc(s), "
                f"{store.count_pages(tenant_id=tenant)} page(s), "
                f"{store.count_chunks(tenant_id=tenant)} chunk(s)"
            )
            for doc in docs:
                print(
                    f"  {doc.document_name} | id={doc.document_id} v{doc.document_version} "
                    f"| hash={doc.content_hash[:12]} | model={doc.model_name} "
                    f"rev={doc.model_revision or 'unknown'}"
                )

        if args.ingest or args.compare or args.query:
            embedder = LocalEmbedder(
                model_name=args.model,
                model_revision=args.revision,
                batch_size=args.batch_size,
                offline_mode=args.offline or None,
            )

        if args.ingest:
            pdf_paths = sorted(args.ingest.glob("*.pdf"))
            if not pdf_paths:
                raise SystemExit(f"No PDF files found in {args.ingest}")
            for pdf_path in pdf_paths:
                res = store.ingest_pdf(
                    pdf_path,
                    embedder,
                    tenant_id=tenant,
                    size=args.size,
                    overlap=args.overlap,
                )
                print(
                    f"  [{res.status.upper()}] {res.document_name} | id={res.document_id} "
                    f"| chunks={res.chunk_count} {f'({res.reason})' if res.reason else ''}"
                )
            print(
                f"Tenant '{tenant}' totals: "
                f"{store.count_documents(tenant_id=tenant)} docs, "
                f"{store.count_pages(tenant_id=tenant)} pages, "
                f"{store.count_chunks(tenant_id=tenant)} chunks."
            )

        if args.compare:
            revision = embedder.model_revision
            index = store.load_tenant_index(
                tenant_id=tenant,
                model_name=embedder.model_name,
                model_revision=revision,
            )
            ranked_pg: list[list[tuple[str, int]]] = []
            expected: list[tuple[str, int]] = []
            for query in DEMO_QUERIES:
                comp = compare_retrieval(
                    query,
                    embedder,
                    index,
                    store,
                    tenant_id=tenant,
                    top_k=args.top_k,
                )
                print(
                    f"Query: {comp.query}\n"
                    f"  Exact rank match: {comp.exact_rank_match} | "
                    f"Overlap: {comp.chunk_id_overlap}/{args.top_k} | "
                    f"Max score diff: {comp.max_score_diff:.8f}"
                )
            for query, doc_name, page_num in EVAL_QUERIES:
                vec = embedder.embed_query(query)
                pg_res = store.search_similar(
                    vec,
                    tenant_id=tenant,
                    model_name=embedder.model_name,
                    model_revision=revision,
                    top_k=3,
                )
                ranked_pg.append([(r.document_name, r.page_number) for r in pg_res])
                expected.append((doc_name, page_num))
            metrics = compute_ranking_metrics(ranked_pg, expected, ks=(1, 3))
            print("\nPreliminary pgvector evaluation (6 answerable queries, 3 PDFs / 6 chunks):")
            for k, v in metrics.items():
                print(f"  {k}: {v:.4f}")

        if args.query:
            vec = embedder.embed_query(args.query)
            results = store.search_similar(
                vec,
                tenant_id=tenant,
                model_name=embedder.model_name,
                model_revision=embedder.model_revision,
                top_k=args.top_k,
            )
            for res in results:
                print(
                    f"[{res.rank}] {res.document_name} p{res.page_number} "
                    f"({res.score:.4f}) {res.chunk_id}: {' '.join(res.text.split())}"
                )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
