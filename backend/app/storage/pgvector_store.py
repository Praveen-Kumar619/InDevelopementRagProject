"""PostgreSQL + pgvector storage for document metadata and validated embeddings."""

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
)
from app.ingestion.chunker import DEFAULT_OVERLAP, DEFAULT_SIZE, Chunk, chunk_pages
from app.ingestion.pdf_loader import PageRecord, extract_pages
from app.ingestion.text_cleaner import clean_pages
from app.retrieval.vector_search import (
    DEMO_QUERIES,
    EmbeddingCompatibilityError,
    SearchResult,
    VectorIndex,
    build_vector_index,
    search_index,
)

DEFAULT_EMBEDDING_DIMENSION = 384
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class StorageError(Exception):
    """Raised when persistent vector storage configuration or operations fail."""


@dataclass(frozen=True)
class DocumentMetadata:
    """Logical document identity and content hash stored in PostgreSQL."""

    document_id: str
    document_version: int
    tenant_id: str
    document_name: str
    content_hash: str
    total_pages: int


@dataclass(frozen=True)
class RetrievalComparison:
    """Side-by-side comparison between in-memory NumPy and pgvector retrieval."""

    query: str
    exact_rank_match: bool
    chunk_id_overlap: int
    max_score_diff: float
    numpy_results: tuple[SearchResult, ...]
    pgvector_results: tuple[SearchResult, ...]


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
    """Validate identity, model metadata, and vector integrity before DB insert."""
    if not chunk.chunk_id.strip():
        raise ValueError("chunk_id must be non-empty.")
    if not chunk.document_id.strip():
        raise ValueError(f"Chunk '{chunk.chunk_id}' is missing document_id.")
    if not chunk.tenant_id.strip():
        raise ValueError(f"Chunk '{chunk.chunk_id}' is missing tenant_id.")
    if not chunk.model_name.strip():
        raise EmbeddingCompatibilityError(
            f"Chunk '{chunk.chunk_id}' is missing embedding model_name."
        )
    if chunk.document_version < 1:
        raise ValueError(f"Chunk '{chunk.chunk_id}' has invalid document_version.")
    if chunk.page_number < 1:
        raise ValueError(f"Chunk '{chunk.chunk_id}' has invalid page_number.")

    vec = np.asarray(chunk.embedding, dtype=np.float32)
    if vec.ndim != 1:
        raise ValueError(
            f"Embedding for chunk '{chunk.chunk_id}' must be 1D, got shape {vec.shape}."
        )
    if vec.shape[0] != expected_dimension:
        raise EmbeddingCompatibilityError(
            f"Chunk '{chunk.chunk_id}' has {vec.shape[0]} dimensions; "
            f"schema expects {expected_dimension}."
        )
    if chunk.embedding_dimension not in (0, expected_dimension):
        raise EmbeddingCompatibilityError(
            f"Chunk '{chunk.chunk_id}' metadata reports {chunk.embedding_dimension} dims; "
            f"schema expects {expected_dimension}."
        )
    if not np.all(np.isfinite(vec)):
        raise ValueError(
            f"Embedding for chunk '{chunk.chunk_id}' contains NaN or infinite values."
        )
    if float(np.linalg.norm(vec)) == 0.0:
        raise ValueError(
            f"Embedding for chunk '{chunk.chunk_id}' has zero magnitude and cannot be stored."
        )
    return vec


def _format_vector_literal(vector: np.ndarray) -> str:
    """Format a 1D float32 vector as a pgvector SQL literal like '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(v):.8g}" for v in vector) + "]"


def _document_from_pages(pages: Sequence[PageRecord]) -> DocumentMetadata:
    """Build one DocumentMetadata record from a single file's extracted pages."""
    if not pages:
        raise ValueError("Cannot build DocumentMetadata from an empty page list.")
    first = pages[0]
    if not first.document_id or not first.document_id.strip():
        raise ValueError("PageRecord must have a non-empty document_id.")
    return DocumentMetadata(
        document_id=first.document_id,
        document_version=first.document_version,
        tenant_id=first.tenant_id,
        document_name=first.document_name,
        content_hash=first.content_hash,
        total_pages=first.total_pages,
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
        raise StorageError(
            f"Could not connect to PostgreSQL: {error}"
        ) from error

    try:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        register_vector(conn)
    except Exception as error:
        conn.close()
        raise StorageError(
            f"Connected to PostgreSQL but could not enable/register pgvector: {error}"
        ) from error
    return conn


class PgVectorStore:
    """Thin, explicit PostgreSQL + pgvector store aligned with Milestone 5.1 rules."""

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
        with self._conn.cursor() as cur:
            cur.execute(sql)
        self._conn.commit()

    def upsert_document(self, doc: DocumentMetadata) -> None:
        """Insert or update a logical document version record."""
        if doc.document_version < 1 or doc.total_pages < 1:
            raise ValueError("document_version and total_pages must be >= 1.")
        if not doc.document_id.strip() or not doc.tenant_id.strip():
            raise ValueError("document_id and tenant_id must be non-empty.")

        sql = """
            INSERT INTO documents (
                document_id, document_version, tenant_id, document_name, content_hash, total_pages
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (document_id, document_version) DO UPDATE SET
                tenant_id = EXCLUDED.tenant_id,
                document_name = EXCLUDED.document_name,
                content_hash = EXCLUDED.content_hash,
                total_pages = EXCLUDED.total_pages;
        """
        with self._conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    doc.document_id,
                    doc.document_version,
                    doc.tenant_id,
                    doc.document_name,
                    doc.content_hash,
                    doc.total_pages,
                ),
            )
        self._conn.commit()

    def upsert_chunks(self, embedded_chunks: Sequence[EmbeddedChunk]) -> int:
        """Validate and upsert embedded chunks inside a single transaction."""
        if not embedded_chunks:
            return 0

        validated: list[tuple[EmbeddedChunk, np.ndarray]] = []
        first_model = embedded_chunks[0].model_name
        first_revision = embedded_chunks[0].model_revision
        for chunk in embedded_chunks:
            vec = validate_chunk_for_storage(
                chunk, expected_dimension=self.expected_dimension
            )
            if chunk.model_name != first_model:
                raise EmbeddingCompatibilityError(
                    f"Cannot store mixed models in one batch: '{first_model}' vs '{chunk.model_name}'."
                )
            if chunk.model_revision != first_revision:
                raise EmbeddingCompatibilityError(
                    f"Cannot store mixed revisions for '{first_model}': "
                    f"'{first_revision}' vs '{chunk.model_revision}'."
                )
            validated.append((chunk, vec))

        sql = """
            INSERT INTO chunks (
                chunk_id, document_id, document_version, tenant_id, document_name,
                page_number, text, model_name, model_revision, embedding_dimension,
                normalized, token_count, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (chunk_id) DO UPDATE SET
                document_name = EXCLUDED.document_name,
                text = EXCLUDED.text,
                model_name = EXCLUDED.model_name,
                model_revision = EXCLUDED.model_revision,
                embedding_dimension = EXCLUDED.embedding_dimension,
                normalized = EXCLUDED.normalized,
                token_count = EXCLUDED.token_count,
                embedding = EXCLUDED.embedding;
        """
        with self._conn.cursor() as cur:
            for chunk, vec in validated:
                cur.execute(
                    sql,
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        chunk.document_version,
                        chunk.tenant_id,
                        chunk.document_name,
                        chunk.page_number,
                        chunk.text,
                        chunk.model_name,
                        chunk.model_revision,
                        self.expected_dimension,
                        chunk.normalized,
                        chunk.token_count,
                        _format_vector_literal(vec),
                    ),
                )
        self._conn.commit()
        return len(validated)

    def search_similar(
        self,
        query_vector: np.ndarray,
        *,
        model_name: str,
        top_k: int = 3,
        tenant_id: str | None = None,
        model_revision: str | None = None,
    ) -> list[SearchResult]:
        """Run exact pgvector cosine similarity search filtered by model compatibility.

        pgvector's `<=>` operator returns cosine distance (`1 - cosine_similarity`),
        so we project `1 - (embedding <=> query)` to match NumPy cosine similarity.
        """
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not model_name or not model_name.strip():
            raise EmbeddingCompatibilityError("model_name must be non-empty.")

        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self.expected_dimension:
            raise EmbeddingCompatibilityError(
                f"Query vector must be 1D with {self.expected_dimension} dims, "
                f"got shape {query.shape}."
            )
        if not np.all(np.isfinite(query)):
            raise ValueError("query_vector contains NaN or infinite values.")
        if float(np.linalg.norm(query)) == 0.0:
            raise ValueError(
                "Query embedding has zero magnitude (norm=0) and cannot be ranked meaningfully."
            )

        literal = _format_vector_literal(query)
        clauses = ["model_name = %s"]
        filter_params: list[Any] = [model_name.strip()]
        if tenant_id is not None:
            clauses.append("tenant_id = %s")
            filter_params.append(tenant_id)
        if model_revision is not None:
            clauses.append("model_revision = %s")
            filter_params.append(model_revision)

        where_sql = " AND ".join(clauses)
        sql = f"""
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
            WHERE {where_sql}
            ORDER BY embedding <=> %s::vector ASC, chunk_id ASC
            LIMIT %s;
        """
        params: list[Any] = [literal, *filter_params, literal, top_k]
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

    def count_documents(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents;")
            return int(cur.fetchone()[0])

    def count_chunks(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks;")
            return int(cur.fetchone()[0])


def compare_retrieval(
    query: str,
    embedder: LocalEmbedder,
    numpy_index: VectorIndex,
    store: PgVectorStore,
    *,
    top_k: int = 3,
    tenant_id: str | None = None,
) -> RetrievalComparison:
    """Compare in-memory NumPy cosine ranking vs pgvector cosine ranking."""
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
            model_name=embedder.model_name,
            top_k=top_k,
            tenant_id=tenant_id,
            model_revision=embedder.model_revision,
        )
    )

    np_ids = [r.chunk_id for r in np_results]
    pg_ids = [r.chunk_id for r in pg_results]
    exact_match = np_ids == pg_ids
    overlap = len(set(np_ids) & set(pg_ids))

    pg_score_map = {r.chunk_id: r.score for r in pg_results}
    diffs = [
        abs(r.score - pg_score_map[r.chunk_id])
        for r in np_results
        if r.chunk_id in pg_score_map
    ]
    max_diff = max(diffs) if diffs else 0.0

    return RetrievalComparison(
        query=query,
        exact_rank_match=exact_match,
        chunk_id_overlap=overlap,
        max_score_diff=max_diff,
        numpy_results=np_results,
        pgvector_results=pg_results,
    )


def _ingest_folder(
    folder: Path,
    embedder: LocalEmbedder,
    store: PgVectorStore,
    *,
    size: int,
    overlap: int,
    tenant_id: str,
) -> VectorIndex:
    """Extract, clean, chunk, embed, and store all PDFs in `folder`."""
    pdf_paths = sorted(folder.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDF files found in {folder}")

    all_embedded: list[EmbeddedChunk] = []
    for pdf_path in pdf_paths:
        pages = clean_pages(extract_pages(pdf_path, tenant_id=tenant_id))
        doc = _document_from_pages(pages)
        chunks: list[Chunk] = chunk_pages(pages, size=size, overlap=overlap)
        embedded = embedder.embed_chunks(chunks)
        store.upsert_document(doc)
        store.upsert_chunks(embedded)
        all_embedded.extend(embedded)

    return build_vector_index(all_embedded)


def main() -> None:
    """Initialize schema, ingest PDFs, query pgvector, or compare with NumPy."""
    parser = argparse.ArgumentParser(description="PostgreSQL + pgvector store CLI.")
    parser.add_argument("--database-url", help="PostgreSQL URL (defaults to DATABASE_URL).")
    parser.add_argument("--init", action="store_true", help="Apply schema.sql idempotently.")
    parser.add_argument("--ingest", type=Path, help="Ingest and embed PDFs from a folder.")
    parser.add_argument("--compare", type=Path, help="Ingest folder and compare NumPy vs pgvector.")
    parser.add_argument("--query", help="Run a similarity query against stored pgvector chunks.")
    parser.add_argument("--tenant-id", default="default")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--offline", action="store_true", help="Load model from local cache only.")
    args = parser.parse_args()

    db_url = get_database_url(args.database_url)
    conn = connect_pgvector(db_url)
    try:
        store = PgVectorStore(conn)
        if args.init or args.ingest or args.compare:
            store.initialize_schema()
            print("Schema initialized.")

        embedder = LocalEmbedder(
            model_name=args.model,
            batch_size=args.batch_size,
            offline_mode=args.offline or None,
        )

        if args.ingest:
            index = _ingest_folder(
                args.ingest,
                embedder,
                store,
                size=args.size,
                overlap=args.overlap,
                tenant_id=args.tenant_id,
            )
            print(
                f"Ingested {len(index.chunks)} chunks "
                f"(DB totals: {store.count_documents()} docs, {store.count_chunks()} chunks)."
            )

        if args.compare:
            index = _ingest_folder(
                args.compare,
                embedder,
                store,
                size=args.size,
                overlap=args.overlap,
                tenant_id=args.tenant_id,
            )
            for query in DEMO_QUERIES:
                comp = compare_retrieval(
                    query,
                    embedder,
                    index,
                    store,
                    top_k=args.top_k,
                    tenant_id=args.tenant_id,
                )
                print(
                    f"Query: {comp.query}\n"
                    f"  Exact rank match: {comp.exact_rank_match} | "
                    f"Overlap: {comp.chunk_id_overlap}/{args.top_k} | "
                    f"Max score diff: {comp.max_score_diff:.8f}"
                )

        if args.query:
            vec = embedder.embed_query(args.query)
            results = store.search_similar(
                vec,
                model_name=embedder.model_name,
                top_k=args.top_k,
                tenant_id=args.tenant_id,
                model_revision=embedder.model_revision,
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

