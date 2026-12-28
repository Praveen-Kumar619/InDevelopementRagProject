"""Generate dense vector embeddings locally using Sentence Transformers."""

import argparse
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.ingestion.chunker import DEFAULT_OVERLAP, DEFAULT_SIZE, Chunk, chunk_pages
from app.ingestion.pdf_loader import extract_pages
from app.ingestion.text_cleaner import clean_pages

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 32


class EmbeddingError(Exception):
    """Raised when the embedding model fails to load or generate vectors."""


@dataclass(frozen=True)
class EmbeddedChunk:
    """A document chunk paired with its dense vector and identity metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    document_version: int
    tenant_id: str
    page_number: int
    text: str
    embedding: np.ndarray
    model_name: str
    token_count: int | None = None
    truncated: bool = False


def build_embedding_matrix(embedded_chunks: Sequence[EmbeddedChunk]) -> np.ndarray:
    """Stack embedded chunk vectors into a 2D float32 matrix of shape (N, D)."""
    if not embedded_chunks:
        raise ValueError("Cannot build an embedding matrix from an empty list.")
    vectors = [chunk.embedding for chunk in embedded_chunks]
    dims = {vec.shape for vec in vectors}
    if len(dims) != 1:
        raise ValueError(f"Inconsistent embedding shapes found: {dims}")
    return np.vstack(vectors).astype(np.float32, copy=False)


class LocalEmbedder:
    """Reusable CPU-friendly local embedder backed by Sentence Transformers.

    The underlying model is loaded once and cached on the instance so it is not
    reloaded for every chunk or query.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        batch_size: int = DEFAULT_BATCH_SIZE,
        normalize_embeddings: bool = True,
        device: str = "cpu",
        model: Any | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")

        self.model_name = model_name.strip()
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self._model = model

    def load(self) -> Any:
        """Load and cache the SentenceTransformer model on first use."""
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as error:
            raise EmbeddingError(
                f"Failed to load embedding model '{self.model_name}': {error}"
            ) from error
        return self._model

    @property
    def embedding_dimension(self) -> int:
        """Return the vector dimension produced by the loaded model."""
        model = self.load()
        getter = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        dim = getter() if getter is not None else None
        if dim is None:
            raise EmbeddingError(
                f"Model '{self.model_name}' did not report an embedding dimension."
            )
        return int(dim)

    @property
    def max_seq_length(self) -> int | None:
        """Return the model's maximum input length in tokens, if available."""
        model = self.load()
        value = getattr(model, "max_seq_length", None)
        return int(value) if value is not None else None

    def count_tokens(self, text: str) -> int | None:
        """Count tokenizer tokens without truncation, if a tokenizer is available."""
        model = self.load()
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            return None
        token_ids = tokenizer.encode(text, add_special_tokens=True, truncation=False)
        return len(token_ids)

    def _validate_texts(self, texts: Sequence[str]) -> list[str]:
        cleaned: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Input text at index {idx} must be non-empty.")
            cleaned.append(item)
        return cleaned

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of texts into a 2D float32 array of shape (N, D)."""
        if len(texts) == 0:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)

        valid_texts = self._validate_texts(texts)
        model = self.load()

        try:
            raw = model.encode(
                valid_texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as error:
            raise EmbeddingError(
                f"Failed to generate embeddings with '{self.model_name}': {error}"
            ) from error

        matrix = np.asarray(raw, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.shape[0] != len(valid_texts):
            raise EmbeddingError(
                f"Expected {len(valid_texts)} embeddings, got {matrix.shape[0]}."
            )
        if not np.all(np.isfinite(matrix)):
            raise EmbeddingError("Generated embeddings contain NaN or infinite values.")
        return matrix

    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text string and return a 1D float32 vector."""
        return self.embed_batch([text])[0]

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a user query using the same model configuration as chunks."""
        return self.embed_text(query)

    def embed_chunks(self, chunks: Sequence[Chunk]) -> list[EmbeddedChunk]:
        """Embed document chunks while preserving identity and citation metadata.

        Detects chunks whose token count exceeds the model's `max_seq_length`
        and marks `truncated=True` with a warning so silent truncation is visible.
        """
        if not chunks:
            return []

        max_tokens = self.max_seq_length
        texts = [chunk.text for chunk in chunks]
        token_counts = [self.count_tokens(text) for text in texts]
        matrix = self.embed_batch(texts)

        embedded: list[EmbeddedChunk] = []
        truncated_ids: list[str] = []
        for chunk, vector, token_count in zip(chunks, matrix, token_counts):
            is_truncated = (
                max_tokens is not None
                and token_count is not None
                and token_count > max_tokens
            )
            if is_truncated:
                truncated_ids.append(chunk.chunk_id)
            embedded.append(
                EmbeddedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    document_version=chunk.document_version,
                    tenant_id=chunk.tenant_id,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    embedding=vector,
                    model_name=self.model_name,
                    token_count=token_count,
                    truncated=is_truncated,
                )
            )

        if truncated_ids:
            warnings.warn(
                f"{len(truncated_ids)} chunk(s) exceeded max_seq_length "
                f"({max_tokens} tokens) for '{self.model_name}' and will be truncated: "
                f"{', '.join(truncated_ids[:5])}",
                UserWarning,
                stacklevel=2,
            )
        return embedded


def main() -> None:
    """Run ingestion + local embedding generation over a folder of PDFs."""
    parser = argparse.ArgumentParser(
        description="Extract, clean, chunk and embed PDFs locally."
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args()

    pdf_paths = sorted(args.folder.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDF files found in {args.folder}")

    total_pages = 0
    all_chunks: list[Chunk] = []
    for pdf_path in pdf_paths:
        pages = clean_pages(extract_pages(pdf_path))
        total_pages += len(pages)
        all_chunks.extend(chunk_pages(pages, size=args.size, overlap=args.overlap))

    embedder = LocalEmbedder(model_name=args.model, batch_size=args.batch_size)

    load_start = time.perf_counter()
    embedder.load()
    load_seconds = time.perf_counter() - load_start

    encode_start = time.perf_counter()
    embedded_chunks = embedder.embed_chunks(all_chunks)
    encode_seconds = time.perf_counter() - encode_start

    matrix = build_embedding_matrix(embedded_chunks)
    first_norm = float(np.linalg.norm(matrix[0]))
    sample_values = np.round(matrix[0, :8], 5).tolist()
    truncated_count = sum(1 for item in embedded_chunks if item.truncated)
    token_counts = [item.token_count for item in embedded_chunks if item.token_count is not None]

    print(f"Model: {embedder.model_name}")
    print(f"Max sequence length: {embedder.max_seq_length} tokens")
    print(f"Documents processed: {len(pdf_paths)}")
    print(f"Pages extracted: {total_pages}")
    print(f"Chunks generated: {len(all_chunks)}")
    print(f"Embeddings generated: {len(embedded_chunks)}")
    print(f"Embedding dimensions: {matrix.shape[1]}")
    print(f"Embedding matrix shape: {matrix.shape}")
    print(f"Embedding dtype: {matrix.dtype}")
    print(f"Truncated chunks: {truncated_count}")
    if token_counts:
        print(f"Chunk token range: min={min(token_counts)}, max={max(token_counts)}")
    print(f"Model load time: {load_seconds:.3f}s")
    print(f"Embedding generation time: {encode_seconds:.3f}s")
    print(f"First chunk ID: {embedded_chunks[0].chunk_id} ({embedded_chunks[0].document_name} p{embedded_chunks[0].page_number})")
    print(f"First embedding L2 norm: {first_norm:.6f}")
    print(f"First embedding (first 8 dims): {sample_values}")


if __name__ == "__main__":
    main()

