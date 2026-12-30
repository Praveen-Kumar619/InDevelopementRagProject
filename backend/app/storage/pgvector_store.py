"""PostgreSQL + pgvector storage with atomic ingestion, dedup, and tenant scoping."""

import argparse
import os
import time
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


class ChunkConflictError(ValueError):
    """Raised when inserting a chunk_id that already exists with conflicting ownership."""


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
    file_format: str = "pdf"
    chunking_strategy: str = "fixed"
    chunking_config_hash: str = ""
    extraction_config_hash: str = ""
    retrieval_profile: str = "default"
    extraction_status: str = "complete"
    extraction_warnings: str | None = None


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
            f"Chunk '{chunk.chunk_id}' metadata reports {chunk.embedding_dimension} dimensions; "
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
    chunking_strategy: str = "fixed",
    chunking_config_hash: str = "",
    extraction_config_hash: str = "",
    retrieval_profile: str = "default",
    extraction_status: str = "complete",
    extraction_warnings: str | None = None,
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
        file_format=first.file_format,
        chunking_strategy=chunking_strategy,
        chunking_config_hash=chunking_config_hash,
        extraction_config_hash=extraction_config_hash,
        retrieval_profile=retrieval_profile,
        extraction_status=extraction_status,
        extraction_warnings=extraction_warnings,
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
        corpus_namespace: str | None = None,
    ) -> None:
        if expected_dimension < 1:
            raise ValueError("expected_dimension must be >= 1.")
        self._conn = connection
        self.expected_dimension = expected_dimension
        self._explicit_namespace = (
            corpus_namespace.strip()
            if isinstance(corpus_namespace, str) and corpus_namespace.strip()
            else None
        )

    def get_corpus_namespace(self) -> str:
        """Return a credential-free SHA-256 identity for `(host, port, database, schema)`.

        Prevents cached BM25 indexes from being shared across different databases
        or schemas that happen to have identical `(tenant_id, retrieval_profile, revision)`.
        """
        import hashlib

        if self._explicit_namespace is not None:
            raw = f"explicit:{self._explicit_namespace}"
            return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

        info = getattr(self._conn, "info", None)
        host = str(getattr(info, "host", "") or "")
        port = str(getattr(info, "port", "") or "")
        with self._conn.cursor() as cur:
            cur.execute("SELECT current_database(), current_schema();")
            row = cur.fetchone()
        db_name = str(row[0] or "") if row else ""
        schema_name = str(row[1] or "") if row else ""
        raw = f"{host}|{port}|{db_name}|{schema_name}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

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
        document_name: str | None = None,
        expected_model_name: str | None = None,
        expected_model_revision: str | None = None,
    ) -> list[tuple[EmbeddedChunk, np.ndarray]]:
        """Validate uniqueness, tenant/document matching, model compatibility, and vectors."""
        validated: list[tuple[EmbeddedChunk, np.ndarray]] = []
        seen_chunk_ids: set[str] = set()
        first_model = expected_model_name or embedded_chunks[0].model_name
        first_revision = (
            expected_model_revision
            if expected_model_revision is not None
            else embedded_chunks[0].model_revision
        )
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
            if document_name is not None and chunk.document_name != document_name:
                raise ValueError(
                    f"Chunk '{chunk.chunk_id}' has document_name '{chunk.document_name}', "
                    f"expected '{document_name}'."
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
        chunking_strategy: str = "fixed",
        chunking_config_hash: str = "",
        extraction_config_hash: str = "",
        retrieval_profile: str = "default",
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
              AND d.chunking_strategy = %s
              AND d.chunking_config_hash = %s
              AND d.extraction_config_hash = %s
              AND d.retrieval_profile = %s
              AND d.extraction_status = 'complete'
            ORDER BY d.document_version DESC
            LIMIT 1;
        """
        with self._conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    tenant,
                    content_hash,
                    model_name,
                    model_revision,
                    chunk_size,
                    chunk_overlap,
                    chunking_strategy,
                    chunking_config_hash,
                    extraction_config_hash,
                    retrieval_profile,
                ),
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

        Validates complete page sets, metadata consistency across document/pages/chunks,
        and model compatibility before opening the transaction. Rejects conflicting
        chunk IDs instead of silently overwriting existing rows.
        """
        tenant = require_tenant_id(doc.tenant_id)
        if doc.document_version < 1 or doc.total_pages < 1:
            raise ValueError("document_version and total_pages must be >= 1.")
        if doc.chunk_size < 1 or not (0 <= doc.chunk_overlap < doc.chunk_size):
            raise ValueError("Need chunk_size >= 1 and 0 <= chunk_overlap < chunk_size.")
        if not doc.document_id.strip() or not doc.content_hash.strip():
            raise ValueError("document_id and content_hash must be non-empty.")
        if not pages:
            raise ValueError("Cannot ingest a document with zero pages.")

        # Validate all pages BEFORE opening the write transaction.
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
            if page.document_name != doc.document_name:
                raise ValueError(
                    f"Page {page.page_number} document_name '{page.document_name}' "
                    f"does not match '{doc.document_name}'."
                )
            if page.content_hash != doc.content_hash:
                raise ValueError(
                    f"Page {page.page_number} content_hash does not match DocumentMetadata."
                )
            if page.total_pages != doc.total_pages:
                raise ValueError(
                    f"Page {page.page_number} total_pages={page.total_pages} "
                    f"does not match DocumentMetadata total_pages={doc.total_pages}."
                )
            if page.page_number in page_numbers:
                raise ValueError(f"Duplicate page_number {page.page_number} in document.")
            if not (1 <= page.page_number <= doc.total_pages):
                raise ValueError(
                    f"Page number {page.page_number} is out of range 1..{doc.total_pages}."
                )
            page_numbers.add(page.page_number)

        expected_pages = set(range(1, doc.total_pages + 1))
        if page_numbers != expected_pages:
            missing = sorted(expected_pages - page_numbers)
            raise ValueError(
                f"Incomplete page set for '{doc.document_name}': missing page(s) {missing}."
            )

        validated_chunks = (
            self._validate_chunk_batch(
                embedded_chunks,
                tenant_id=tenant,
                document_id=doc.document_id,
                document_version=doc.document_version,
                document_name=doc.document_name,
                expected_model_name=doc.model_name,
                expected_model_revision=doc.model_revision,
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
                tenant_id, document_id, document_version, document_name, file_format,
                content_hash, total_pages, chunk_size, chunk_overlap,
                chunking_strategy, chunking_config_hash, extraction_config_hash,
                retrieval_profile, extraction_status, extraction_warnings,
                model_name, model_revision
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
        """
        page_sql = """
            INSERT INTO document_pages (
                tenant_id, document_id, document_version, page_number, physical_page_number,
                raw_text, cleaned_text, text_source,
                source_unit_type, source_location, section_title, extraction_method
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
        """
        # Plain INSERT (no silent ON CONFLICT overwrite): prevents same-tenant or
        # cross-tenant chunk_id collisions from clobbering another document's data.
        chunk_sql = """
            INSERT INTO chunks (
                chunk_id, tenant_id, document_id, document_version, document_name,
                page_number, physical_page_number, retrieval_profile,
                file_format, source_unit_type, source_location, section_title,
                text, model_name, model_revision, embedding_dimension,
                normalized, token_count, truncated, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector);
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
                            doc.file_format,
                            doc.content_hash,
                            doc.total_pages,
                            doc.chunk_size,
                            doc.chunk_overlap,
                            doc.chunking_strategy,
                            doc.chunking_config_hash,
                            doc.extraction_config_hash,
                            doc.retrieval_profile,
                            doc.extraction_status,
                            doc.extraction_warnings,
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
                                page.physical_page_number,
                                raw_text,
                                page.text,
                                "extracted",
                                page.source_unit_type,
                                page.source_location,
                                page.section_title,
                                page.extraction_method,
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
                                chunk.physical_page_number,
                                doc.retrieval_profile,
                                chunk.file_format,
                                chunk.source_unit_type,
                                chunk.source_location,
                                chunk.section_title,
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
        except Exception as error:
            if _is_unique_violation(error):
                if model_name is not None:
                    existing = self.find_indexed_document(
                        tenant_id=tenant,
                        content_hash=doc.content_hash,
                        model_name=model_name,
                        model_revision=model_revision,
                        chunk_size=doc.chunk_size,
                        chunk_overlap=doc.chunk_overlap,
                        chunking_strategy=doc.chunking_strategy,
                        chunking_config_hash=doc.chunking_config_hash,
                        extraction_config_hash=doc.extraction_config_hash,
                        retrieval_profile=doc.retrieval_profile,
                    )
                    if existing is not None:
                        return existing
                constraint = getattr(getattr(error, "diag", None), "constraint_name", "") or ""
                if "chunks_pkey" in constraint or "chunk_id" in str(error):
                    raise ChunkConflictError(
                        f"Chunk ID collision detected while ingesting '{doc.document_name}'; "
                        "refusing to overwrite existing chunk data."
                    ) from error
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

    def ingest_file(
        self,
        file_path: str | Path,
        embedder: LocalEmbedder,
        *,
        tenant_id: str,
        size: int = DEFAULT_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        registry: Any | None = None,
        chunker_config: Any | None = None,
        retrieval_profile: str = "default",
    ) -> IngestResult:
        """Idempotently ingest any supported document format via DocumentLoaderRegistry."""
        from app.ingestion.chunkers import ChunkerConfig, chunk_pages_with_strategy
        from app.ingestion.document_loader import (
            compute_extraction_fingerprint,
            default_registry,
        )

        tenant = require_tenant_id(tenant_id)
        profile = retrieval_profile.strip() if retrieval_profile and retrieval_profile.strip() else "default"
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"No such file: {path}")

        cfg = (
            chunker_config
            if chunker_config is not None
            else ChunkerConfig(strategy="fixed", chunk_size=size, chunk_overlap=overlap)
        )
        cfg_hash = "" if cfg.strategy == "fixed" and cfg.chunk_size == size and cfg.chunk_overlap == overlap else cfg.config_hash()

        active_registry = registry if registry is not None else default_registry()
        loader = active_registry.get_loader(path)
        ext_hash = compute_extraction_fingerprint(loader)

        content_hash = compute_file_hash(path)
        revision = embedder.model_revision
        existing = self.find_indexed_document(
            tenant_id=tenant,
            content_hash=content_hash,
            model_name=embedder.model_name,
            model_revision=revision,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            chunking_strategy=cfg.strategy,
            chunking_config_hash=cfg_hash,
            extraction_config_hash=ext_hash,
            retrieval_profile=profile,
        )
        if existing is not None:
            return existing

        loaded = active_registry.load(path, tenant_id=tenant)
        pages = clean_pages(loaded.to_page_records())
        chunks = chunk_pages_with_strategy(pages, cfg, embedder=embedder)
        embedded = embedder.embed_chunks(chunks)
        doc = _document_from_pages(
            pages,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            model_name=embedder.model_name,
            model_revision=revision,
            chunking_strategy=cfg.strategy,
            chunking_config_hash=cfg_hash,
            extraction_config_hash=ext_hash,
            retrieval_profile=profile,
            extraction_status=loaded.extraction_status,
            extraction_warnings="; ".join(loaded.warnings) if loaded.warnings else None,
        )
        return self.ingest_document(doc, pages, embedded)

    def _assert_profile_consistent(
        self,
        *,
        tenant_id: str,
        retrieval_profile: str,
        model_name: str | None = None,
        model_revision: str | None = None,
        include_incomplete: bool = False,
    ) -> None:
        """Ensure a retrieval_profile does not silently mix incompatible configs or duplicate extractions."""
        status_clause = "" if include_incomplete else "AND extraction_status = 'complete'"
        model_clauses: list[str] = []
        params: list[Any] = [tenant_id, retrieval_profile]
        if model_name is not None:
            model_clauses.append("AND model_name = %s")
            params.append(model_name)
        if model_revision is not None:
            model_clauses.append("AND model_revision = %s")
            params.append(model_revision)
        model_sql = " ".join(model_clauses)

        # When model_name/revision are not explicitly filtered (standalone BM25),
        # ensure the profile does not mix multiple embedding models or revisions either.
        distinct_expr = (
            "(chunk_size, chunk_overlap, chunking_strategy, chunking_config_hash)"
            if model_name is not None and model_revision is not None
            else "(COALESCE(model_name, ''), COALESCE(model_revision, ''), chunk_size, chunk_overlap, chunking_strategy, chunking_config_hash)"
        )
        sql_chunk_cfg = f"""
            SELECT COUNT(DISTINCT {distinct_expr})
            FROM documents
            WHERE tenant_id = %s
              AND retrieval_profile = %s
              {model_sql}
              {status_clause};
        """
        sql_dup_extract = f"""
            SELECT COUNT(*) FROM (
                SELECT content_hash
                FROM documents
                WHERE tenant_id = %s
                  AND retrieval_profile = %s
                  {model_sql}
                  {status_clause}
                GROUP BY content_hash
                HAVING COUNT(DISTINCT extraction_config_hash) > 1
            ) dup;
        """
        with self._conn.cursor() as cur:
            cur.execute(sql_chunk_cfg, tuple(params))
            row1 = cur.fetchone()
            if not row1 or not isinstance(row1[0], int):
                return
            distinct_chunk_configs = int(row1[0])
            cur.execute(sql_dup_extract, tuple(params))
            row2 = cur.fetchone()
            dup_extracts = int(row2[0]) if row2 and isinstance(row2[0], int) else 0
        if distinct_chunk_configs > 1 or dup_extracts > 0:
            raise StorageError(
                f"Incompatible indexing configurations detected under tenant='{tenant_id}', "
                f"retrieval_profile='{retrieval_profile}'. Use a dedicated retrieval_profile per configuration."
            )

    def get_corpus_revision(
        self,
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
    ) -> int:
        """Return the committed corpus revision for (tenant_id, retrieval_profile).

        Returns 0 if no corpus mutation has ever been recorded for this scope.
        """
        tenant = require_tenant_id(tenant_id)
        profile = retrieval_profile.strip() or "default"
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT revision
                FROM corpus_revisions
                WHERE tenant_id = %s AND retrieval_profile = %s;
                """,
                (tenant, profile),
            )
            row = cur.fetchone()
        return int(row[0]) if row is not None else 0

    def search_similar(
        self,
        query_vector: np.ndarray,
        *,
        tenant_id: str,
        model_name: str,
        model_revision: str | None,
        top_k: int = 3,
        retrieval_profile: str | None = "default",
        include_incomplete: bool = False,
        strict_profile: bool = True,
    ) -> list[SearchResult]:
        """Run tenant-scoped, profile-scoped, revision-compatible exact pgvector search."""
        tenant = require_tenant_id(tenant_id)
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not model_name or not model_name.strip():
            raise EmbeddingCompatibilityError("model_name must be non-empty.")
        if model_revision is None or not model_revision.strip():
            raise EmbeddingCompatibilityError(
                f"A verified model_revision is required to query '{model_name}'."
            )

        query = validate_embedding_vector(
            query_vector,
            expected_dimension=self.expected_dimension,
            normalized=False,  # cosine distance <=> handles arbitrary non-zero norms
            label="query_vector",
        )
        literal = _format_vector_literal(query)
        profile_clause = "AND c.retrieval_profile = %s" if retrieval_profile is not None else ""
        status_clause = "" if include_incomplete else "AND d.extraction_status = 'complete'"
        sql = f"""
            SELECT
                c.chunk_id,
                c.document_id::text,
                c.document_name,
                c.document_version,
                c.tenant_id,
                c.page_number,
                c.text,
                1 - (c.embedding <=> %s::vector) AS similarity,
                c.file_format,
                c.source_unit_type,
                c.source_location,
                c.section_title,
                c.physical_page_number
            FROM chunks c
            JOIN documents d
              ON d.tenant_id = c.tenant_id
             AND d.document_id = c.document_id
             AND d.document_version = c.document_version
            WHERE c.tenant_id = %s
              AND c.model_name = %s
              AND c.model_revision = %s
              {profile_clause}
              {status_clause}
              AND c.truncated = FALSE
            ORDER BY c.embedding <=> %s::vector ASC, c.chunk_id ASC
            LIMIT %s;
        """
        params: list[Any] = [literal, tenant, model_name.strip(), model_revision.strip()]
        if retrieval_profile is not None:
            params.append(retrieval_profile.strip())
        params.extend([literal, top_k])
        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        if retrieval_profile is not None and strict_profile:
            self._assert_profile_consistent(
                tenant_id=tenant,
                retrieval_profile=retrieval_profile.strip(),
                model_name=model_name.strip(),
                model_revision=model_revision.strip(),
                include_incomplete=include_incomplete,
            )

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
                file_format=row[8] if len(row) > 8 else "pdf",
                source_unit_type=row[9] if len(row) > 9 else "page",
                source_location=row[10] if len(row) > 10 else None,
                section_title=row[11] if len(row) > 11 else None,
                physical_page_number=int(row[12]) if len(row) > 12 and row[12] is not None else None,
                retrieval_method="dense",
                retrieval_profile=retrieval_profile.strip() if retrieval_profile else "default",
                dense_score=float(row[7]),
                dense_rank=rank,
            )
            for rank, row in enumerate(rows, start=1)
        ]

    def load_bm25_chunks(
        self,
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
        include_incomplete: bool = False,
        model_name: str | None = None,
        model_revision: str | None = None,
        strict_profile: bool = True,
    ) -> list[Any]:
        """Load tenant- and profile-scoped chunks for BM25 index construction.

        Applies the same corpus eligibility and profile consistency rules as dense retrieval.
        """
        _, records = self.load_bm25_snapshot(
            tenant_id=tenant_id,
            retrieval_profile=retrieval_profile,
            include_incomplete=include_incomplete,
            model_name=model_name,
            model_revision=model_revision,
            strict_profile=strict_profile,
        )
        return records

    def load_bm25_snapshot(
        self,
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
        include_incomplete: bool = False,
        model_name: str | None = None,
        model_revision: str | None = None,
        strict_profile: bool = True,
    ) -> tuple[int, list[Any]]:
        """Atomically read `(corpus_revision, eligible_chunks)` from one MVCC snapshot."""
        from app.retrieval.bm25_search import BM25ChunkRecord

        tenant = require_tenant_id(tenant_id)
        profile = retrieval_profile.strip() or "default"
        clean_model = model_name.strip() if model_name and model_name.strip() else None
        clean_rev = model_revision.strip() if model_revision and model_revision.strip() else None

        if clean_model is not None and clean_rev is None:
            raise EmbeddingCompatibilityError(
                f"A verified model_revision is required when scoping BM25 to '{clean_model}'."
            )

        status_clause = "" if include_incomplete else "AND d.extraction_status = 'complete'"
        model_clauses: list[str] = []
        params: list[Any] = [tenant, profile]
        if clean_model is not None:
            model_clauses.append("AND c.model_name = %s")
            params.append(clean_model)
        if clean_rev is not None:
            model_clauses.append("AND c.model_revision = %s")
            params.append(clean_rev)
        model_sql = " ".join(model_clauses)

        sql = f"""
            SELECT
                c.chunk_id,
                c.document_id::text,
                c.document_name,
                c.document_version,
                c.tenant_id,
                c.page_number,
                c.text,
                c.file_format,
                c.source_unit_type,
                c.source_location,
                c.section_title,
                c.physical_page_number,
                c.retrieval_profile
            FROM chunks c
            JOIN documents d
              ON d.tenant_id = c.tenant_id
             AND d.document_id = c.document_id
             AND d.document_version = c.document_version
            WHERE c.tenant_id = %s
              AND c.retrieval_profile = %s
              {model_sql}
              {status_clause}
              AND c.truncated = FALSE
            ORDER BY c.chunk_id ASC;
        """

        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY;")
                cur.execute(
                    """
                    SELECT revision
                    FROM corpus_revisions
                    WHERE tenant_id = %s AND retrieval_profile = %s;
                    """,
                    (tenant, profile),
                )
                rev_row = cur.fetchone()
                revision = int(rev_row[0]) if rev_row is not None else 0

                if strict_profile:
                    self._assert_profile_consistent(
                        tenant_id=tenant,
                        retrieval_profile=profile,
                        model_name=clean_model,
                        model_revision=clean_rev,
                        include_incomplete=include_incomplete,
                    )

                cur.execute(sql, tuple(params))
                rows = cur.fetchall()

        records = [
            BM25ChunkRecord(
                chunk_id=row[0],
                document_id=row[1],
                document_name=row[2],
                document_version=int(row[3]),
                tenant_id=row[4],
                page_number=int(row[5]),
                text=row[6],
                file_format=row[7],
                source_unit_type=row[8],
                source_location=row[9],
                section_title=row[10],
                physical_page_number=int(row[11]) if row[11] is not None else None,
                retrieval_profile=row[12],
            )
            for row in rows
        ]
        return revision, records

    def delete_document(
        self,
        *,
        tenant_id: str,
        document_id: str,
        document_version: int | None = None,
    ) -> int:
        """Delete a tenant-scoped document (and cascading pages/chunks). Returns deleted rows."""
        tenant = require_tenant_id(tenant_id)
        if not document_id or not document_id.strip():
            raise ValueError("document_id must be non-empty.")
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                if document_version is None:
                    cur.execute(
                        "DELETE FROM documents WHERE tenant_id = %s AND document_id = %s;",
                        (tenant, document_id.strip()),
                    )
                else:
                    cur.execute(
                        "DELETE FROM documents WHERE tenant_id = %s AND document_id = %s AND document_version = %s;",
                        (tenant, document_id.strip(), document_version),
                    )
                return int(cur.rowcount or 0)

    def load_tenant_index(
        self,
        *,
        tenant_id: str,
        model_name: str,
        model_revision: str | None,
        retrieval_profile: str | None = "default",
        include_incomplete: bool = False,
        strict_profile: bool = True,
    ) -> VectorIndex:
        """Load one tenant's compatible stored chunks into an immutable NumPy VectorIndex."""
        tenant = require_tenant_id(tenant_id)
        if model_revision is None or not model_revision.strip():
            raise EmbeddingCompatibilityError(
                f"A verified model_revision is required to load index for '{model_name}'."
            )
        profile_clause = "AND retrieval_profile = %s" if retrieval_profile is not None else ""
        sql = f"""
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
                embedding,
                file_format,
                source_unit_type,
                source_location,
                section_title,
                physical_page_number
            FROM chunks
            WHERE tenant_id = %s
              AND model_name = %s
              AND model_revision = %s
              {profile_clause}
            ORDER BY chunk_id ASC;
        """
        params: list[Any] = [tenant, model_name, model_revision.strip()]
        if retrieval_profile is not None:
            params.append(retrieval_profile.strip())
        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        if retrieval_profile is not None and strict_profile:
            self._assert_profile_consistent(
                tenant_id=tenant,
                retrieval_profile=retrieval_profile.strip(),
                model_name=model_name.strip(),
                model_revision=model_revision.strip(),
                include_incomplete=include_incomplete,
            )

        if not rows:
            raise ValueError(
                f"No stored chunks found for tenant='{tenant}', model='{model_name}', "
                f"revision='{model_revision}'."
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
                embedding=(
                    row[13].to_numpy().astype(np.float32, copy=False)
                    if hasattr(row[13], "to_numpy")
                    else np.asarray(row[13], dtype=np.float32)
                ),
                model_name=row[7],
                model_revision=row[8],
                embedding_dimension=int(row[9]),
                normalized=bool(row[10]),
                token_count=int(row[11]) if row[11] is not None else None,
                truncated=bool(row[12]),
                file_format=row[14] if len(row) > 14 else "pdf",
                source_unit_type=row[15] if len(row) > 15 else "page",
                source_location=row[16] if len(row) > 16 else None,
                section_title=row[17] if len(row) > 17 else None,
                physical_page_number=int(row[18]) if len(row) > 18 and row[18] is not None else None,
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
    retrieval_profile: str | None = "default",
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
            retrieval_profile=retrieval_profile,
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
    parser.add_argument(
        "--chunking-strategy",
        default="fixed",
        choices=["fixed", "token", "recursive", "semantic"],
        help="Chunking strategy to use during --ingest.",
    )
    parser.add_argument("--max-tokens", type=int, default=180, help="Max tokens per chunk.")
    parser.add_argument("--token-overlap", type=int, default=24, help="Token overlap.")
    parser.add_argument(
        "--retrieval-profile",
        "--profile",
        dest="retrieval_profile",
        default="default",
        help="Retrieval corpus/profile identifier (default: 'default').",
    )
    parser.add_argument("--recursive", action="store_true", help="Traverse subdirectories during --ingest.")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR fallback during --ingest.")
    parser.add_argument("--no-tables", action="store_true", help="Disable structured PDF table extraction.")
    parser.add_argument("--ocr-lang", default="eng", help="Tesseract OCR language code.")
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
            from app.ingestion.batch_service import ingest_directory
            from app.ingestion.chunkers import ChunkerConfig
            from app.ingestion.document_loader import default_registry
            from app.ingestion.ocr import OCRConfig

            ocr_cfg = OCRConfig(enabled=not args.no_ocr, language=args.ocr_lang)
            registry = default_registry(ocr_config=ocr_cfg, extract_tables=not args.no_tables)
            chunk_cfg = ChunkerConfig(
                strategy=args.chunking_strategy,
                chunk_size=args.size,
                chunk_overlap=args.overlap,
                max_tokens=args.max_tokens,
                token_overlap=args.token_overlap,
            )
            if args.ingest.is_file():
                res = store.ingest_file(
                    args.ingest,
                    embedder,
                    tenant_id=tenant,
                    size=args.size,
                    overlap=args.overlap,
                    registry=registry,
                    chunker_config=chunk_cfg,
                    retrieval_profile=args.retrieval_profile,
                )
                print(
                    f"  [{res.status.upper()}] {res.document_name} | id={res.document_id} "
                    f"| chunks={res.chunk_count} {f'({res.reason})' if res.reason else ''}"
                )
            elif args.ingest.is_dir():
                summary = ingest_directory(
                    args.ingest,
                    store,
                    embedder,
                    tenant_id=tenant,
                    recursive=args.recursive,
                    registry=registry,
                    chunker_config=chunk_cfg,
                    retrieval_profile=args.retrieval_profile,
                )
                for item in summary.files:
                    print(
                        f"  [{item.status.upper()}] {item.file_name} | units={item.source_units} "
                        f"| chunks={item.chunks} {f'({item.reason})' if item.reason else ''}"
                    )
                print(
                    f"Batch summary: discovered={summary.total_discovered}, "
                    f"indexed={summary.indexed_count}, skipped={summary.skipped_count}, "
                    f"unsupported={summary.unsupported_count}, failed={summary.failed_count}, "
                    f"elapsed={summary.elapsed_seconds:.2f}s"
                )
            else:
                raise SystemExit(f"Path not found: {args.ingest}")
            print(
                f"Tenant '{tenant}' totals: "
                f"{store.count_documents(tenant_id=tenant)} docs, "
                f"{store.count_pages(tenant_id=tenant)} pages, "
                f"{store.count_chunks(tenant_id=tenant)} chunks."
            )

        if args.compare:
            pdf_paths = sorted(args.compare.glob("*.pdf"))
            if not pdf_paths:
                raise SystemExit(f"No PDF files found in {args.compare}")
            # Idempotently ensure the specified corpus folder is indexed for this tenant.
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
            revision = embedder.model_revision
            index = store.load_tenant_index(
                tenant_id=tenant,
                model_name=embedder.model_name,
                model_revision=revision,
                retrieval_profile=args.retrieval_profile,
            )
            ranked_pg: list[list[tuple[str, int]]] = []
            expected: list[tuple[str, int]] = []
            np_latencies_ms: list[float] = []
            pg_latencies_ms: list[float] = []
            print(
                f"\nComparing NumPy vs pgvector on tenant='{tenant}' "
                f"({len(index.chunks)} chunks, model={embedder.model_name}, rev={revision}):"
            )
            for query in DEMO_QUERIES:
                q_vec = embedder.embed_query(query)
                t0 = time.perf_counter()
                np_res = search_index(
                    q_vec,
                    index,
                    top_k=args.top_k,
                    query_model_name=embedder.model_name,
                    query_model_revision=revision,
                )
                np_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                pg_res = store.search_similar(
                    q_vec,
                    tenant_id=tenant,
                    model_name=embedder.model_name,
                    model_revision=revision,
                    top_k=args.top_k,
                    retrieval_profile=args.retrieval_profile,
                )
                pg_latencies_ms.append((time.perf_counter() - t1) * 1000.0)

                np_ids = [r.chunk_id for r in np_res]
                pg_ids = [r.chunk_id for r in pg_res]
                pg_scores = {r.chunk_id: r.score for r in pg_res}
                diffs = [abs(r.score - pg_scores[r.chunk_id]) for r in np_res if r.chunk_id in pg_scores]
                max_diff = max(diffs) if diffs else 0.0
                print(
                    f"Query: {query}\n"
                    f"  Exact rank match: {np_ids == pg_ids} | "
                    f"Overlap: {len(set(np_ids) & set(pg_ids))}/{args.top_k} | "
                    f"Max score diff: {max_diff:.8f}"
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
            print(
                f"\nPreliminary pgvector evaluation (6 answerable queries, "
                f"{len(pdf_paths)} PDFs / {len(index.chunks)} chunks):"
            )
            for k, v in metrics.items():
                print(f"  {k}: {v:.4f}")
            print(
                f"\nMean search-only latency (excl. embedding generation, tiny corpus):\n"
                f"  NumPy:    {sum(np_latencies_ms) / len(np_latencies_ms):.3f} ms/query\n"
                f"  pgvector: {sum(pg_latencies_ms) / len(pg_latencies_ms):.3f} ms/query"
            )

        if args.query:
            vec = embedder.embed_query(args.query)
            results = store.search_similar(
                vec,
                tenant_id=tenant,
                model_name=embedder.model_name,
                model_revision=embedder.model_revision,
                top_k=args.top_k,
                retrieval_profile=args.retrieval_profile,
            )
            for res in results:
                loc = (
                    res.source_location
                    or (f"page {res.physical_page_number or res.page_number}" if res.file_format == "pdf" else f"unit {res.page_number}")
                )
                print(
                    f"[{res.rank}] {res.document_name} — {loc} "
                    f"({res.score:.4f}) {res.chunk_id}: {' '.join(res.text.split())}"
                )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
