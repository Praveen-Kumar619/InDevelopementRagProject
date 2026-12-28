"""Unit and integration tests for local embedding generation."""

import warnings

import numpy as np
import pytest

from app.embeddings.embedder import (
    DEFAULT_MODEL_NAME,
    EmbeddingError,
    LocalEmbedder,
    build_embedding_matrix,
)
from app.ingestion.chunker import Chunk


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False) -> list[int]:
        tokens = text.split()
        extra = 2 if add_special_tokens else 0
        return list(range(len(tokens) + extra))


class _FakeModel:
    """Deterministic lightweight stand-in for unit tests."""

    def __init__(self, dim: int = 4, max_seq_length: int = 10, return_nan: bool = False) -> None:
        self._dim = dim
        self.max_seq_length = max_seq_length
        self.tokenizer = _FakeTokenizer()
        self.return_nan = return_nan
        self.last_batch_size: int | None = None

    def get_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.last_batch_size = batch_size
        vectors = []
        for idx, text in enumerate(texts):
            vec = np.array([len(text) + 1, idx + 1, 2.0, 0.5], dtype=np.float32)[: self._dim]
            if self.return_nan:
                vec[0] = np.nan
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors).astype(np.float32)


def _sample_chunk(chunk_id: str, doc_id: str, name: str, page: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        document_name=name,
        document_version=1,
        tenant_id="tenant-a",
        page_number=page,
        text=text,
    )


def test_embed_text_and_query_shape_dtype_and_normalization():
    embedder = LocalEmbedder(model=_FakeModel(dim=4), normalize_embeddings=True)

    vec = embedder.embed_text("Employees receive 18 days annual leave.")
    query_vec = embedder.embed_query("How many vacation days?")

    assert isinstance(vec, np.ndarray)
    assert vec.shape == (4,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-6)
    assert query_vec.shape == (4,)


def test_embed_batch_respects_batch_size_and_empty_list():
    fake = _FakeModel(dim=4)
    embedder = LocalEmbedder(model=fake, batch_size=2)

    empty = embedder.embed_batch([])
    assert empty.shape == (0, 4)

    matrix = embedder.embed_batch(["first", "second", "third"])
    assert matrix.shape == (3, 4)
    assert fake.last_batch_size == 2
    assert np.all(np.isfinite(matrix))


def test_empty_input_raises_value_error():
    embedder = LocalEmbedder(model=_FakeModel(dim=4))

    with pytest.raises(ValueError):
        embedder.embed_text("")
    with pytest.raises(ValueError):
        embedder.embed_query("   ")
    with pytest.raises(ValueError):
        embedder.embed_batch(["valid", "   "])


def test_invalid_embedder_config_raises_value_error():
    with pytest.raises(ValueError):
        LocalEmbedder(model_name="   ")
    with pytest.raises(ValueError):
        LocalEmbedder(batch_size=0)


def test_non_finite_embedding_raises_error():
    embedder = LocalEmbedder(model=_FakeModel(dim=4, return_nan=True))

    with pytest.raises(EmbeddingError):
        embedder.embed_text("hello")


def test_embed_chunks_preserves_metadata_and_matrix_shape():
    embedder = LocalEmbedder(model=_FakeModel(dim=4, max_seq_length=20))
    chunks = [
        _sample_chunk("uuid-1:v1:p1:c1", "uuid-1", "hr.pdf", 1, "annual leave policy"),
        _sample_chunk("uuid-2:v1:p2:c1", "uuid-2", "finance.pdf", 2, "expense approval rule"),
    ]

    embedded = embedder.embed_chunks(chunks)
    matrix = build_embedding_matrix(embedded)

    assert len(embedded) == 2
    assert matrix.shape == (2, 4)
    assert embedded[0].chunk_id == "uuid-1:v1:p1:c1"
    assert embedded[0].document_id == "uuid-1"
    assert embedded[0].document_name == "hr.pdf"
    assert embedded[0].tenant_id == "tenant-a"
    assert embedded[0].page_number == 1
    assert embedded[0].model_name == DEFAULT_MODEL_NAME
    assert embedded[0].token_count == 5  # 3 words + 2 special tokens
    assert embedded[0].truncated is False


def test_embed_chunks_flags_and_warns_on_truncation():
    embedder = LocalEmbedder(model=_FakeModel(dim=4, max_seq_length=5))
    long_chunk = _sample_chunk("uuid-1:v1:p1:c1", "uuid-1", "hr.pdf", 1, "one two three four five")

    with pytest.warns(UserWarning, match="exceeded max_seq_length"):
        embedded = embedder.embed_chunks([long_chunk])

    assert embedded[0].token_count == 7
    assert embedded[0].truncated is True


def test_invalid_model_name_raises_embedding_error():
    embedder = LocalEmbedder(model_name="nonexistent-org/does-not-exist-rag-test-model")
    with pytest.raises(EmbeddingError):
        embedder.load()


@pytest.mark.integration
def test_real_model_embeds_text_with_384_dimensions():
    embedder = LocalEmbedder(model_name=DEFAULT_MODEL_NAME, normalize_embeddings=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vec = embedder.embed_text("Full-time employees receive 18 days of paid annual leave.")

    assert embedder.embedding_dimension == 384
    assert embedder.max_seq_length == 256
    assert vec.shape == (384,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

