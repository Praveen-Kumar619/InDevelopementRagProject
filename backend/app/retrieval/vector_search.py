"""Vectorized NumPy cosine similarity search for embedded document chunks."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.embeddings.embedder import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL_NAME,
    EmbeddedChunk,
    LocalEmbedder,
    build_embedding_matrix,
)
from app.ingestion.chunker import DEFAULT_OVERLAP, DEFAULT_SIZE, Chunk, chunk_pages
from app.ingestion.pdf_loader import extract_pages
from app.ingestion.text_cleaner import clean_pages

DEMO_QUERIES: tuple[str, ...] = (
    "How many vacation days do employees receive?",
    "How much paid sick leave is available?",
    "When must an expense claim be submitted?",
    "Who approves expenses above the manager's limit?",
    "How quickly must engineers acknowledge critical incidents?",
    "How long does the post-incident review take?",
    "What is the company's maternity leave policy?",
)

# Ground-truth (document_name, page_number) for the 6 answerable demo queries.
# The maternity leave query is intentionally excluded because it is unsupported
# by the sample corpus and is used only to inspect out-of-scope similarity scores.
EVAL_QUERIES: tuple[tuple[str, str, int], ...] = (
    ("How many vacation days do employees receive?", "hr_leave_policy.pdf", 1),
    ("How much paid sick leave is available?", "hr_leave_policy.pdf", 2),
    ("When must an expense claim be submitted?", "finance_expense_policy.pdf", 1),
    ("Who approves expenses above the manager's limit?", "finance_expense_policy.pdf", 2),
    ("How quickly must engineers acknowledge critical incidents?", "engineering_incident_guide.pdf", 1),
    ("How long does the post-incident review take?", "engineering_incident_guide.pdf", 2),
)


@dataclass(frozen=True)
class SearchResult:
    """A ranked chunk returned by vector similarity search."""

    rank: int
    score: float
    chunk_id: str
    document_id: str
    document_name: str
    document_version: int
    tenant_id: str
    page_number: int
    text: str


def cosine_similarities(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between one query vector (D,) and matrix (N, D).

    Zero-norm vectors safely yield a similarity score of 0.0 instead of NaN.
    """
    query = np.asarray(query_vector, dtype=np.float32)
    docs = np.asarray(matrix, dtype=np.float32)

    if query.ndim != 1:
        raise ValueError(f"query_vector must be 1D, got shape {query.shape}.")
    if docs.ndim != 2:
        raise ValueError(f"matrix must be 2D (N, D), got shape {docs.shape}.")
    if docs.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    if docs.shape[1] != query.shape[0]:
        raise ValueError(
            f"Dimension mismatch: query has {query.shape[0]} dims, "
            f"matrix has {docs.shape[1]} dims."
        )
    if not np.all(np.isfinite(query)):
        raise ValueError("query_vector contains NaN or infinite values.")
    if not np.all(np.isfinite(docs)):
        raise ValueError("matrix contains NaN or infinite values.")

    query_norm = float(np.linalg.norm(query))
    if query_norm == 0.0:
        return np.zeros((docs.shape[0],), dtype=np.float32)

    doc_norms = np.linalg.norm(docs, axis=1)
    dots = docs @ query
    denominators = doc_norms * query_norm

    scores = np.zeros((docs.shape[0],), dtype=np.float32)
    nonzero = denominators > 0.0
    scores[nonzero] = dots[nonzero] / denominators[nonzero]
    return np.clip(scores, -1.0, 1.0)


def search_by_vector(
    query_vector: np.ndarray,
    embedded_chunks: Sequence[EmbeddedChunk],
    top_k: int = 3,
    *,
    matrix: np.ndarray | None = None,
) -> list[SearchResult]:
    """Rank embedded chunks by cosine similarity against a query vector.

    Ties are broken deterministically by `chunk_id` in ascending order.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if not embedded_chunks:
        return []

    doc_matrix = (
        build_embedding_matrix(embedded_chunks) if matrix is None else matrix
    )
    if doc_matrix.shape[0] != len(embedded_chunks):
        raise ValueError(
            f"matrix row count ({doc_matrix.shape[0]}) does not match "
            f"number of chunks ({len(embedded_chunks)})."
        )

    scores = cosine_similarities(query_vector, doc_matrix)
    # Deterministic tie-breaking: highest score first, then chunk_id ascending.
    ranked_indices = sorted(
        range(len(embedded_chunks)),
        key=lambda idx: (-float(scores[idx]), embedded_chunks[idx].chunk_id),
    )

    results: list[SearchResult] = []
    for rank, idx in enumerate(ranked_indices[:top_k], start=1):
        chunk = embedded_chunks[idx]
        results.append(
            SearchResult(
                rank=rank,
                score=float(scores[idx]),
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_name=chunk.document_name,
                document_version=chunk.document_version,
                tenant_id=chunk.tenant_id,
                page_number=chunk.page_number,
                text=chunk.text,
            )
        )
    return results


def search_chunks(
    query: str,
    embedder: LocalEmbedder,
    embedded_chunks: Sequence[EmbeddedChunk],
    top_k: int = 3,
    *,
    matrix: np.ndarray | None = None,
) -> list[SearchResult]:
    """Embed a user query with `embedder` and retrieve the top-K similar chunks."""
    if not embedded_chunks:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        return []
    query_vector = embedder.embed_query(query)
    return search_by_vector(query_vector, embedded_chunks, top_k=top_k, matrix=matrix)


def evaluate_retrieval(
    eval_cases: Sequence[tuple[str, str, int]],
    embedder: LocalEmbedder,
    embedded_chunks: Sequence[EmbeddedChunk],
    *,
    ks: Sequence[int] = (1, 3),
    matrix: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute preliminary Recall@K and MRR against (query, doc_name, page) tuples."""
    if not eval_cases:
        raise ValueError("eval_cases must not be empty.")
    max_k = max(ks)
    recall_hits = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []

    for query, expected_doc, expected_page in eval_cases:
        results = search_chunks(
            query, embedder, embedded_chunks, top_k=max_k, matrix=matrix
        )
        first_hit_rank: int | None = None
        for res in results:
            if res.document_name == expected_doc and res.page_number == expected_page:
                first_hit_rank = res.rank
                break
        if first_hit_rank is not None:
            reciprocal_ranks.append(1.0 / first_hit_rank)
            for k in ks:
                if first_hit_rank <= k:
                    recall_hits[k] += 1
        else:
            reciprocal_ranks.append(0.0)

    metrics = {f"Recall@{k}": recall_hits[k] / len(eval_cases) for k in ks}
    metrics["MRR"] = sum(reciprocal_ranks) / len(eval_cases)
    return metrics


def format_result(query: str, result: SearchResult) -> str:
    """Format a single retrieval result for readable inspection."""
    snippet = " ".join(result.text.split())
    return (
        f"Query: {query}\n"
        f"Rank: {result.rank}\n"
        f"Document: {result.document_name}\n"
        f"Page: {result.page_number}\n"
        f"Chunk ID: {result.chunk_id}\n"
        f"Similarity: {result.score:.4f}\n"
        f"Retrieved text: {snippet}"
    )


def main() -> None:
    """Ingest, embed, search demo queries, and report preliminary retrieval metrics."""
    parser = argparse.ArgumentParser(
        description="Run manual NumPy cosine similarity search over a folder of PDFs."
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args()

    pdf_paths = sorted(args.folder.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDF files found in {args.folder}")

    all_chunks: list[Chunk] = []
    for pdf_path in pdf_paths:
        pages = clean_pages(extract_pages(pdf_path))
        all_chunks.extend(chunk_pages(pages, size=args.size, overlap=args.overlap))

    embedder = LocalEmbedder(model_name=args.model, batch_size=args.batch_size)
    embedded_chunks = embedder.embed_chunks(all_chunks)
    matrix = build_embedding_matrix(embedded_chunks)

    print(
        f"Indexed {len(embedded_chunks)} chunks from {len(pdf_paths)} PDFs "
        f"using {embedder.model_name} (matrix shape: {matrix.shape})\n"
    )
    for query in DEMO_QUERIES:
        results = search_chunks(
            query, embedder, embedded_chunks, top_k=args.top_k, matrix=matrix
        )
        print("=" * 72)
        for res in results:
            print(format_result(query, res))
            print("-" * 72)

    metrics = evaluate_retrieval(
        EVAL_QUERIES, embedder, embedded_chunks, ks=(1, 3), matrix=matrix
    )
    print(
        "\nPreliminary retrieval evaluation (6 answerable queries, tiny synthetic "
        "corpus of 3 PDFs / 6 chunks):"
    )
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()

