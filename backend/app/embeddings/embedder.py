"""Generate and validate dense vector embeddings locally using Sentence Transformers."""

import argparse
import os
import re
import time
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
UNIT_NORM_TOLERANCE = 1e-3
_HF_SNAPSHOT_HASH_RE = re.compile(r"[/\\]snapshots[/\\]([0-9a-f]{40})(?:[/\\]|$)")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class EmbeddingError(Exception):
    """Raised when the embedding model fails to load or produces invalid vectors."""


class TokenLimitExceededError(ValueError):
    """Raised when a query or document chunk exceeds the model's token limit."""


class ModelCompatibilityError(ValueError):
    """Raised when embeddings come from incompatible model names or revisions."""


@dataclass(frozen=True)
class EmbeddedChunk:
    """A document chunk paired with its dense vector, identity, and model metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    document_version: int
    tenant_id: str
    page_number: int
    text: str
    embedding: np.ndarray
    model_name: str
    model_revision: str | None = None
    embedding_dimension: int = 0
    normalized: bool = True
    token_count: int | None = None
    truncated: bool = False
    file_format: str = "pdf"
    source_unit_type: str = "page"
    source_location: str | None = None
    section_title: str | None = None
    chunking_strategy: str = "fixed"
    physical_page_number: int | None = None


def validate_embedding_vector(
    vector: Any,
    *,
    expected_dimension: int | None = None,
    normalized: bool = True,
    label: str = "embedding",
) -> np.ndarray:
    """Validate a single embedding vector for shape, finiteness, norm, and magnitude.

    Shared by both in-memory `VectorIndex` and persistent `PgVectorStore`.
    """
    try:
        vec = np.asarray(vector, dtype=np.float32)
    except Exception as error:
        raise ValueError(f"{label} could not be converted to float32 array: {error}") from error

    if vec.ndim != 1:
        raise ValueError(f"{label} must be 1D, got shape {vec.shape}.")
    if expected_dimension is not None and vec.shape[0] != expected_dimension:
        raise ModelCompatibilityError(
            f"{label} has {vec.shape[0]} dimensions; expected {expected_dimension}."
        )
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{label} contains NaN or infinite values.")

    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise ValueError(f"{label} has zero magnitude (norm=0).")
    if normalized and not np.isclose(norm, 1.0, atol=UNIT_NORM_TOLERANCE):
        raise ValueError(
            f"{label} claims normalized=True but L2 norm is {norm:.6f} "
            f"(expected 1.0 +/- {UNIT_NORM_TOLERANCE})."
        )
    return vec


def assert_models_compatible(
    expected_name: str,
    expected_revision: str | None,
    actual_name: str,
    actual_revision: str | None,
    *,
    context: str = "embeddings",
) -> None:
    """Conservative compatibility check: known immutable revisions must match.

    Rejects mismatched model names, mismatched revisions, and unknown (`None`)
    revisions so unverified embeddings are never silently assumed compatible.
    """
    if not expected_name or not expected_name.strip():
        raise ModelCompatibilityError(f"Expected model_name is missing for {context}.")
    if not actual_name or not actual_name.strip():
        raise ModelCompatibilityError(f"Actual model_name is missing for {context}.")
    if expected_name != actual_name:
        raise ModelCompatibilityError(
            f"Incompatible model names for {context}: '{expected_name}' vs '{actual_name}'."
        )
    if expected_revision is None or not expected_revision.strip():
        raise ModelCompatibilityError(
            f"Unverified model revision (unknown) for '{expected_name}' ({context}). "
            "Provide or resolve a verified model revision hash before mixing embeddings."
        )
    if actual_revision is None or not actual_revision.strip():
        raise ModelCompatibilityError(
            f"Unverified model revision (unknown) for '{actual_name}' ({context}). "
            "Provide or resolve a verified model revision hash before mixing embeddings."
        )
    if expected_revision != actual_revision:
        raise ModelCompatibilityError(
            f"Incompatible model revisions for '{expected_name}' ({context}): "
            f"'{expected_revision}' vs '{actual_revision}'."
        )


def build_embedding_matrix(embedded_chunks: Sequence[EmbeddedChunk]) -> np.ndarray:
    """Stack embedded chunk vectors into a 2D float32 matrix of shape (N, D)."""
    if not embedded_chunks:
        raise ValueError("Cannot build an embedding matrix from an empty list.")
    vectors = [
        validate_embedding_vector(
            chunk.embedding,
            expected_dimension=chunk.embedding_dimension or None,
            normalized=chunk.normalized,
            label=f"Embedding for chunk '{chunk.chunk_id}'",
        )
        for chunk in embedded_chunks
    ]
    dims = {vec.shape[0] for vec in vectors}
    if len(dims) != 1:
        raise ValueError(f"Inconsistent embedding dimensions found: {dims}")
    return np.vstack(vectors).astype(np.float32, copy=False)


def _read_local_hf_cache_revision(model_name: str) -> str | None:
    """Resolve the cached Hugging Face commit hash without making network calls."""
    if "/" not in model_name:
        return None
    hf_home = os.environ.get("HF_HOME")
    hub_cache = os.environ.get("HF_HUB_CACHE") or (
        os.path.join(hf_home, "hub")
        if hf_home
        else os.path.join(Path.home(), ".cache", "huggingface", "hub")
    )
    model_dir = Path(hub_cache) / f"models--{model_name.replace('/', '--')}"
    ref_main = model_dir / "refs" / "main"
    if ref_main.is_file():
        candidate = ref_main.read_text(encoding="utf-8").strip()
        if _HEX_SHA_RE.match(candidate):
            return candidate
    snapshots_dir = model_dir / "snapshots"
    if snapshots_dir.is_dir():
        hashes = sorted(
            p.name for p in snapshots_dir.iterdir() if p.is_dir() and _HEX_SHA_RE.match(p.name)
        )
        if len(hashes) == 1:
            return hashes[0]
    return None


def _detect_model_revision(model: Any, model_name: str) -> str | None:
    """Resolve the actually loaded model revision hash from local metadata."""
    tokenizer = getattr(model, "tokenizer", None)
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, str):
        match = _HF_SNAPSHOT_HASH_RE.search(name_or_path)
        if match:
            return match.group(1)
    card_data = getattr(model, "model_card_data", None)
    revision = getattr(card_data, "revision", None)
    if isinstance(revision, str) and revision.strip():
        return revision.strip()
    return _read_local_hf_cache_revision(model_name)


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
        offline_mode: bool | None = None,
        model_revision: str | None = None,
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
        self.offline_mode = (
            os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"
            if offline_mode is None
            else offline_mode
        )
        self.requested_revision = (
            model_revision.strip() if model_revision and model_revision.strip() else None
        )
        self._model = model
        self._resolved_revision: str | None = None
        self._revision_resolved = False

    def load(self) -> Any:
        """Load and cache the SentenceTransformer model on first use."""
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            load_kwargs: dict[str, Any] = {"device": self.device}
            if self.offline_mode:
                load_kwargs["local_files_only"] = True
            if self.requested_revision is not None:
                load_kwargs["revision"] = self.requested_revision
            self._model = SentenceTransformer(self.model_name, **load_kwargs)
        except Exception as error:
            if self.offline_mode:
                raise EmbeddingError(
                    f"Failed to load local embedding model '{self.model_name}' in offline mode. "
                    f"Ensure it is already downloaded in the local Hugging Face cache "
                    f"(run once without --offline / HF_HUB_OFFLINE=1). Cause: {error}"
                ) from error
            raise EmbeddingError(
                f"Failed to load embedding model '{self.model_name}': {error}"
            ) from error

        resolved = _detect_model_revision(self._model, self.model_name)
        if (
            self.requested_revision is not None
            and resolved is not None
            and resolved != self.requested_revision
        ):
            self._model = None
            raise EmbeddingError(
                f"Requested revision '{self.requested_revision}' for '{self.model_name}', "
                f"but loaded model resolved to '{resolved}'."
            )
        self._resolved_revision = resolved
        self._revision_resolved = True
        return self._model

    @property
    def embedding_dimension(self) -> int:
        """Return the vector dimension produced by the loaded model."""
        model = self.load()
        getter = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        dim = getter() if getter is not None else None
        if dim is None or int(dim) < 1:
            raise EmbeddingError(
                f"Model '{self.model_name}' did not report a valid embedding dimension."
            )
        return int(dim)

    @property
    def model_revision(self) -> str | None:
        """Return the verified loaded revision hash, or None if unresolved.

        Never returns an unverified requested_revision string as proof of load.
        """
        if not self._revision_resolved:
            model = self.load()
            self._resolved_revision = _detect_model_revision(model, self.model_name)
            self._revision_resolved = True
        return self._resolved_revision

    @property
    def max_seq_length(self) -> int | None:
        """Return the model's maximum input length in tokens, if available."""
        model = self.load()
        value = getattr(model, "max_seq_length", None)
        return int(value) if value is not None else None

    def count_tokens(self, text: str) -> int | None:
        """Count tokenizer tokens including special tokens, without truncation."""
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

    def _check_token_limits(
        self, texts: Sequence[str], *, kind: str, labels: Sequence[str] | None = None
    ) -> list[int | None]:
        """Count tokens and reject any input exceeding `max_seq_length`."""
        max_tokens = self.max_seq_length
        token_counts: list[int | None] = []
        for idx, text in enumerate(texts):
            count = self.count_tokens(text)
            token_counts.append(count)
            if max_tokens is not None and count is not None and count > max_tokens:
                label = labels[idx] if labels is not None else f"{kind} at index {idx}"
                hint = (
                    "Shorten or refine your query."
                    if kind == "query"
                    else "Reduce --size or split the chunk into smaller token-bounded pieces before embedding."
                )
                raise TokenLimitExceededError(
                    f"{label} has {count} tokens (including special tokens), exceeding "
                    f"max_seq_length ({max_tokens}) for '{self.model_name}'. {hint}"
                )
        return token_counts

    def _validate_output_matrix(self, raw: Any, expected_rows: int) -> np.ndarray:
        """Validate batch embedding shape, dtype, finiteness, and unit norms."""
        try:
            matrix = np.asarray(raw, dtype=np.float32)
        except Exception as error:
            raise EmbeddingError(
                f"Model '{self.model_name}' returned a non-numeric embedding output: {error}"
            ) from error

        if matrix.ndim != 2:
            raise EmbeddingError(
                f"Expected 2D batch embedding output from '{self.model_name}', "
                f"got {matrix.ndim}D array with shape {matrix.shape}."
            )
        if matrix.shape[0] != expected_rows:
            raise EmbeddingError(
                f"Expected {expected_rows} embeddings, got {matrix.shape[0]}."
            )
        expected_dim = self.embedding_dimension
        if matrix.shape[1] != expected_dim:
            raise EmbeddingError(
                f"Expected embedding dimension {expected_dim} for '{self.model_name}', "
                f"got {matrix.shape[1]}."
            )
        if not np.all(np.isfinite(matrix)):
            raise EmbeddingError("Generated embeddings contain NaN or infinite values.")

        for row_idx, row in enumerate(matrix):
            try:
                validate_embedding_vector(
                    row,
                    expected_dimension=expected_dim,
                    normalized=self.normalize_embeddings,
                    label=f"Embedding row {row_idx}",
                )
            except ValueError as error:
                raise EmbeddingError(str(error)) from error
        return matrix

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of texts into a validated 2D float32 array of shape (N, D)."""
        if len(texts) == 0:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)

        valid_texts = self._validate_texts(texts)
        self._check_token_limits(valid_texts, kind="text")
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

        return self._validate_output_matrix(raw, expected_rows=len(valid_texts))

    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text string and return a validated 1D float32 vector."""
        vec = self.embed_batch([text])[0]
        if vec.ndim != 1 or vec.shape[0] != self.embedding_dimension:
            raise EmbeddingError(
                f"Expected 1D embedding of length {self.embedding_dimension}, got shape {vec.shape}."
            )
        return vec

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a user query, rejecting empty or over-limit queries explicitly."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        self._check_token_limits([query], kind="query", labels=["Query"])
        return self.embed_text(query)

    def embed_chunks(self, chunks: Sequence[Chunk]) -> list[EmbeddedChunk]:
        """Embed document chunks while preserving identity and verified model metadata.

        Rejects any chunk exceeding `max_seq_length` so silently truncated vectors
        cannot enter the searchable index or database.
        """
        if not chunks:
            return []

        texts = [chunk.text for chunk in chunks]
        labels = [
            f"Chunk '{chunk.chunk_id}' ({chunk.document_name} p{chunk.page_number})"
            for chunk in chunks
        ]
        token_counts = self._check_token_limits(texts, kind="chunk", labels=labels)
        matrix = self.embed_batch(texts)
        revision = self.model_revision
        dim = int(matrix.shape[1])

        return [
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
                model_revision=revision,
                embedding_dimension=dim,
                normalized=self.normalize_embeddings,
                token_count=token_count,
                truncated=False,
                file_format=chunk.file_format,
                source_unit_type=chunk.source_unit_type,
                source_location=chunk.source_location,
                section_title=chunk.section_title,
                chunking_strategy=chunk.chunking_strategy,
                physical_page_number=chunk.physical_page_number,
            )
            for chunk, vector, token_count in zip(chunks, matrix, token_counts)
        ]


def main() -> None:
    """Run ingestion + local embedding generation over a folder of PDFs."""
    parser = argparse.ArgumentParser(
        description="Extract, clean, chunk and embed PDFs locally."
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--offline", action="store_true", help="Load model from local cache only.")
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

    embedder = LocalEmbedder(
        model_name=args.model,
        model_revision=args.revision,
        batch_size=args.batch_size,
        offline_mode=args.offline or None,
    )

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
    print(f"Model revision: {embedder.model_revision or 'unknown'}")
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
    print(
        f"First chunk ID: {embedded_chunks[0].chunk_id} "
        f"({embedded_chunks[0].document_name} p{embedded_chunks[0].page_number})"
    )
    print(f"First embedding L2 norm: {first_norm:.6f}")
    print(f"First embedding (first 8 dims): {sample_values}")


if __name__ == "__main__":
    main()
