"""Vectorized NumPy cosine similarity search with aligned immutable index."""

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
    ModelCompatibilityError,
    TokenLimitExceededError,
    assert_models_compatible,
    validate_embedding_vector,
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
# Each query maps to a single relevant source page. The maternity leave query is
# intentionally excluded because it is unsupported by the sample corpus.
EVAL_QUERIES: tuple[tuple[str, str, int], ...] = (
    ("How many vacation days do employees receive?", "hr_leave_policy.pdf", 1),
    ("How much paid sick leave is available?", "hr_leave_policy.pdf", 2),
    ("When must an expense claim be submitted?", "finance_expense_policy.pdf", 1),
    ("Who approves expenses above the manager's limit?", "finance_expense_policy.pdf", 2),
    ("How quickly must engineers acknowledge critical incidents?", "engineering_incident_guide.pdf", 1),
    ("How long does the post-incident review take?", "engineering_incident_guide.pdf", 2),
)


EmbeddingCompatibilityError = ModelCompatibilityError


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
    file_format: str = "pdf"
    source_unit_type: str = "page"
    source_location: str | None = None
    section_title: str | None = None
    physical_page_number: int | None = None
    retrieval_method: str = "dense"
    retrieval_profile: str = "default"
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class VectorIndex:
    """Immutable structure keeping embedding rows and chunk metadata in lockstep.

    `matrix` is copied and marked read-only so external mutation or reordering
    cannot silently misalign vectors and document citations.
    """

    chunks: tuple[EmbeddedChunk, ...]
    chunk_ids: tuple[str, ...]
    matrix: np.ndarray
    model_name: str
    embedding_dimension: int
    model_revision: str | None = None
    normalized: bool = True

    def __post_init__(self) -> None:
        if len(self.chunks) != len(self.chunk_ids) or len(self.chunks) != self.matrix.shape[0]:
            raise ValueError("VectorIndex chunks, chunk_ids, and matrix rows must stay aligned.")
        if tuple(chunk.chunk_id for chunk in self.chunks) != self.chunk_ids:
            raise ValueError("VectorIndex chunk_ids must match chunks ordering exactly.")
        if len(set(self.chunk_ids)) != len(self.chunk_ids):
            raise ValueError("VectorIndex does not allow duplicate chunk_ids.")
        if self.matrix.ndim != 2 or self.matrix.shape[1] != self.embedding_dimension:
            raise ValueError(
                f"VectorIndex matrix shape {self.matrix.shape} does not match "
                f"embedding_dimension={self.embedding_dimension}."
            )
        # Always guarantee the stored matrix cannot be mutated externally.
        if self.matrix.flags.writeable:
            frozen = np.array(self.matrix, dtype=np.float32, copy=True)
            frozen.flags.writeable = False
            object.__setattr__(self, "matrix", frozen)


def build_vector_index(embedded_chunks: Sequence[EmbeddedChunk]) -> VectorIndex:
    """Validate embeddings and build an immutable, aligned `VectorIndex`.

    Rejects mixed models, mixed revisions, mismatched dimensions, non-finite
    values, and zero-norm document vectors before they can enter search results.
    """
    if not embedded_chunks:
        raise ValueError("Cannot build a VectorIndex from an empty chunk sequence.")

    chunks_tuple = tuple(embedded_chunks)
    model_name = chunks_tuple[0].model_name
    model_revision = chunks_tuple[0].model_revision
    normalized = chunks_tuple[0].normalized
    vectors: list[np.ndarray] = []

    for chunk in chunks_tuple:
        if not chunk.model_name or not chunk.model_name.strip():
            raise EmbeddingCompatibilityError(
                f"Chunk '{chunk.chunk_id}' is missing embedding model_name metadata."
            )
        if chunk.truncated:
            raise ValueError(
                f"Chunk '{chunk.chunk_id}' is marked truncated=True and cannot be indexed."
            )
        if chunk.token_count is not None and chunk.token_count < 1:
            raise ValueError(
                f"Chunk '{chunk.chunk_id}' has invalid token_count={chunk.token_count}."
            )
        assert_models_compatible(
            model_name,
            model_revision,
            chunk.model_name,
            chunk.model_revision,
            context=f"index chunk '{chunk.chunk_id}'",
        )
        if chunk.normalized != normalized:
            raise EmbeddingCompatibilityError(
                f"Cannot mix normalized={normalized} and normalized={chunk.normalized} "
                f"embeddings in one index (chunk '{chunk.chunk_id}')."
            )
        vec = validate_embedding_vector(
            chunk.embedding,
            expected_dimension=chunk.embedding_dimension or None,
            normalized=chunk.normalized,
            label=f"Embedding for chunk '{chunk.chunk_id}'",
        )
        vectors.append(vec)

    dims = {vec.shape[0] for vec in vectors}
    if len(dims) != 1:
        raise EmbeddingCompatibilityError(
            f"Inconsistent embedding dimensions in index for '{model_name}': {dims}."
        )

    matrix = np.vstack(vectors).astype(np.float32, copy=True)
    matrix.flags.writeable = False

    return VectorIndex(
        chunks=chunks_tuple,
        chunk_ids=tuple(chunk.chunk_id for chunk in chunks_tuple),
        matrix=matrix,
        model_name=model_name,
        embedding_dimension=int(matrix.shape[1]),
        model_revision=model_revision,
        normalized=normalized,
    )


def cosine_similarities(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between one query vector (D,) and matrix (N, D).

    Zero-norm vectors safely yield a mathematical similarity score of 0.0 instead
    of NaN. Search entry points (`build_vector_index` and `search_index`) reject
    zero-norm vectors so invalid embeddings never produce misleading rankings.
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


def _validate_compatibility(
    index: VectorIndex,
    query_vector: np.ndarray,
    *,
    query_model_name: str | None,
    query_model_revision: str | None,
) -> np.ndarray:
    """Ensure query vector and index belong to the exact same embedding space."""
    if query_model_name is not None:
        assert_models_compatible(
            index.model_name,
            index.model_revision,
            query_model_name,
            query_model_revision,
            context="query vs index",
        )
    elif query_model_revision is not None and query_model_revision != index.model_revision:
        raise EmbeddingCompatibilityError(
            f"Query model revision '{query_model_revision}' does not match "
            f"index model revision '{index.model_revision or 'unknown'}' for '{index.model_name}'."
        )

    return validate_embedding_vector(
        query_vector,
        expected_dimension=index.embedding_dimension,
        normalized=index.normalized,
        label="query_vector",
    )


def search_index(
    query_vector: np.ndarray,
    index: VectorIndex,
    top_k: int = 3,
    *,
    query_model_name: str | None = None,
    query_model_revision: str | None = None,
) -> list[SearchResult]:
    """Rank chunks inside an aligned `VectorIndex` by cosine similarity.

    Ties are broken deterministically by `chunk_id` in ascending order.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    query = _validate_compatibility(
        index,
        query_vector,
        query_model_name=query_model_name,
        query_model_revision=query_model_revision,
    )
    scores = cosine_similarities(query, index.matrix)
    ranked_indices = sorted(
        range(len(index.chunks)),
        key=lambda idx: (-float(scores[idx]), index.chunk_ids[idx]),
    )

    return [
        SearchResult(
            rank=rank,
            score=float(scores[idx]),
            chunk_id=index.chunks[idx].chunk_id,
            document_id=index.chunks[idx].document_id,
            document_name=index.chunks[idx].document_name,
            document_version=index.chunks[idx].document_version,
            tenant_id=index.chunks[idx].tenant_id,
            page_number=index.chunks[idx].page_number,
            text=index.chunks[idx].text,
            file_format=index.chunks[idx].file_format,
            source_unit_type=index.chunks[idx].source_unit_type,
            source_location=index.chunks[idx].source_location,
            section_title=index.chunks[idx].section_title,
            physical_page_number=index.chunks[idx].physical_page_number,
        )
        for rank, idx in enumerate(ranked_indices[:top_k], start=1)
    ]


def search_by_vector(
    query_vector: np.ndarray,
    embedded_chunks: Sequence[EmbeddedChunk],
    top_k: int = 3,
    *,
    query_model_name: str | None = None,
    query_model_revision: str | None = None,
) -> list[SearchResult]:
    """Convenience wrapper that builds a validated `VectorIndex` and searches it."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if not embedded_chunks:
        return []
    index = build_vector_index(embedded_chunks)
    return search_index(
        query_vector,
        index,
        top_k=top_k,
        query_model_name=query_model_name,
        query_model_revision=query_model_revision,
    )


def search_chunks(
    query: str,
    embedder: LocalEmbedder,
    target: VectorIndex | Sequence[EmbeddedChunk],
    top_k: int = 3,
) -> list[SearchResult]:
    """Embed a user query and retrieve the top-K compatible chunks.

    Passing a pre-built `VectorIndex` avoids rebuilding the matrix per query.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if isinstance(target, VectorIndex):
        index = target
    else:
        if not target:
            return []
        index = build_vector_index(target)

    query_vector = embedder.embed_query(query)
    return search_index(
        query_vector,
        index,
        top_k=top_k,
        query_model_name=embedder.model_name,
        query_model_revision=embedder.model_revision,
    )


def compute_ranking_metrics(
    ranked_results: Sequence[Sequence[tuple[str, int]]],
    expected_targets: Sequence[tuple[str, int]],
    *,
    ks: Sequence[int] = (1, 3),
) -> dict[str, float]:
    """Compute Recall@K and truncated MRR@max(ks) from pre-ranked (doc, page) hits.

    Assumes exactly one relevant `(document_name, page_number)` per query.
    Because only the top `max(ks)` results are inspected, the reciprocal rank
    metric is truncated MRR (`MRR@max(ks)`), not unrestricted MRR.
    """
    if not expected_targets:
        raise ValueError("expected_targets must not be empty.")
    if len(ranked_results) != len(expected_targets):
        raise ValueError("ranked_results and expected_targets must have equal length.")
    if not ks or any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in ks):
        raise ValueError("ks must be a non-empty sequence of positive integers.")

    unique_ks = tuple(sorted(set(ks)))
    max_k = unique_ks[-1]
    recall_hits = {k: 0 for k in unique_ks}
    reciprocal_ranks: list[float] = []

    for results, expected in zip(ranked_results, expected_targets):
        first_hit_rank: int | None = None
        for rank, candidate in enumerate(results[:max_k], start=1):
            if candidate == expected:
                first_hit_rank = rank
                break
        if first_hit_rank is not None:
            reciprocal_ranks.append(1.0 / first_hit_rank)
            for k in unique_ks:
                if first_hit_rank <= k:
                    recall_hits[k] += 1
        else:
            reciprocal_ranks.append(0.0)

    metrics = {f"Recall@{k}": recall_hits[k] / len(expected_targets) for k in unique_ks}
    metrics[f"MRR@{max_k}"] = sum(reciprocal_ranks) / len(expected_targets)
    return metrics


def evaluate_retrieval(
    eval_cases: Sequence[tuple[str, str, int]],
    embedder: LocalEmbedder,
    target: VectorIndex | Sequence[EmbeddedChunk],
    *,
    ks: Sequence[int] = (1, 3),
) -> dict[str, float]:
    """Run queries and compute preliminary Recall@K and truncated MRR@max(ks).

    Assumes one relevant `(document_name, page_number)` per query.
    """
    if not eval_cases:
        raise ValueError("eval_cases must not be empty.")
    if not ks or any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in ks):
        raise ValueError("ks must be a non-empty sequence of positive integers.")

    max_k = max(ks)
    index = target if isinstance(target, VectorIndex) else build_vector_index(target)
    ranked_results: list[list[tuple[str, int]]] = []
    expected_targets: list[tuple[str, int]] = []

    for query, expected_doc, expected_page in eval_cases:
        results = search_chunks(query, embedder, index, top_k=max_k)
        ranked_results.append([(r.document_name, r.page_number) for r in results])
        expected_targets.append((expected_doc, expected_page))

    return compute_ranking_metrics(ranked_results, expected_targets, ks=ks)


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


def _print_search_results(query: str, results: Sequence[SearchResult]) -> None:
    print("=" * 72)
    for res in results:
        print(format_result(query, res))
        print("-" * 72)


def run_interactive_loop(
    embedder: LocalEmbedder, index: VectorIndex, top_k: int
) -> None:
    """Prompt for user queries repeatedly, reusing the loaded model and index."""
    print("Interactive search ready. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            raw_query = input("\nEnter query: ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive search.")
            break

        query = raw_query.strip()
        if not query:
            print("Please enter a non-empty query.")
            continue
        if query.lower() in {"exit", "quit"}:
            print("Exiting interactive search.")
            break

        try:
            results = search_chunks(query, embedder, index, top_k=top_k)
        except (TokenLimitExceededError, ValueError) as error:
            print(f"Query error: {error}")
            continue
        _print_search_results(query, results)


def main() -> None:
    """Ingest, embed, and search PDFs in demo, single-query, or interactive mode."""
    parser = argparse.ArgumentParser(
        description="Run manual NumPy cosine similarity search over a folder of PDFs."
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--offline", action="store_true", help="Load model from local cache only.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--query", help="Run a single user-supplied query.")
    mode_group.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive query loop reusing the loaded model and index.",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        raise SystemExit("--top-k must be >= 1")

    pdf_paths = sorted(args.folder.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDF files found in {args.folder}")

    all_chunks: list[Chunk] = []
    for pdf_path in pdf_paths:
        pages = clean_pages(extract_pages(pdf_path))
        all_chunks.extend(chunk_pages(pages, size=args.size, overlap=args.overlap))

    embedder = LocalEmbedder(
        model_name=args.model,
        batch_size=args.batch_size,
        offline_mode=args.offline or None,
    )
    embedded_chunks = embedder.embed_chunks(all_chunks)
    index = build_vector_index(embedded_chunks)

    print(
        f"Indexed {len(index.chunks)} chunks from {len(pdf_paths)} PDFs "
        f"using {index.model_name} (revision: {index.model_revision or 'unknown'}, "
        f"matrix shape: {index.matrix.shape})\n"
    )

    if args.query is not None:
        query = args.query.strip()
        if not query:
            raise SystemExit("--query must be non-empty.")
        results = search_chunks(query, embedder, index, top_k=args.top_k)
        _print_search_results(query, results)
        return

    if args.interactive:
        run_interactive_loop(embedder, index, top_k=args.top_k)
        return

    for query in DEMO_QUERIES:
        results = search_chunks(query, embedder, index, top_k=args.top_k)
        _print_search_results(query, results)

    metrics = evaluate_retrieval(EVAL_QUERIES, embedder, index, ks=(1, 3))
    print(
        "\nPreliminary retrieval evaluation (6 answerable queries, tiny synthetic "
        "corpus of 3 PDFs / 6 chunks, single relevant page per query):"
    )
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()
