"""Unit and integration tests for local embedding generation."""

import sys
import types

import numpy as np
import pytest

from app.embeddings.embedder import (
    DEFAULT_MODEL_NAME,
    EmbeddingError,
    LocalEmbedder,
    ModelCompatibilityError,
    TokenLimitExceededError,
    assert_models_compatible,
    build_embedding_matrix,
    validate_embedding_vector,
)
from app.ingestion.chunker import Chunk


class _FakeTokenizer:
    def __init__(self, name_or_path: str = "fake/model") -> None:
        self.name_or_path = name_or_path

    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False) -> list[int]:
        tokens = text.split()
        extra = 2 if add_special_tokens else 0
        return list(range(len(tokens) + extra))


class _FakeModel:
    """Deterministic lightweight stand-in for unit tests."""

    def __init__(
        self,
        dim: int = 4,
        max_seq_length: int = 10,
        return_nan: bool = False,
        return_inf: bool = False,
        custom_output: np.ndarray | None = None,
        tokenizer_path: str = "fake/model",
    ) -> None:
        self._dim = dim
        self.max_seq_length = max_seq_length
        self.tokenizer = _FakeTokenizer(name_or_path=tokenizer_path)
        self.return_nan = return_nan
        self.return_inf = return_inf
        self.custom_output = custom_output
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
        if self.custom_output is not None:
            return self.custom_output
        vectors = []
        for idx, text in enumerate(texts):
            vec = np.array([len(text) + 1, idx + 1, 2.0, 0.5], dtype=np.float32)[: self._dim]
            if self.return_nan:
                vec[0] = np.nan
            if self.return_inf:
                vec[0] = np.inf
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if np.isfinite(norm) and norm > 0:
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


@pytest.mark.parametrize(
    "kwargs",
    [
        {"return_nan": True},
        {"return_inf": True},
        {"custom_output": np.ones((1, 3), dtype=np.float32)},  # wrong embedding dim
        {"custom_output": np.ones((1, 1, 4), dtype=np.float32)},  # unexpected 3D output
        {"custom_output": np.ones((2, 4), dtype=np.float32)},  # wrong batch size
        {"custom_output": np.ones((4,), dtype=np.float32)},  # unexpected 1D batch output
        {"custom_output": np.full((1, 4), 2.0, dtype=np.float32)},  # not unit normalized
    ],
)
def test_invalid_model_outputs_raise_embedding_error(kwargs):
    embedder = LocalEmbedder(model=_FakeModel(dim=4, **kwargs), normalize_embeddings=True)
    with pytest.raises(EmbeddingError):
        embedder.embed_batch(["valid text"])


def test_embed_chunks_preserves_metadata_and_matrix_shape():
    fake = _FakeModel(
        dim=4,
        max_seq_length=20,
        tokenizer_path="/cache/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    )
    embedder = LocalEmbedder(model=fake)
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
    assert embedded[0].model_revision == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert embedded[0].embedding_dimension == 4
    assert embedded[0].normalized is True
    assert embedded[0].token_count == 5  # 3 words + 2 special tokens
    assert embedded[0].truncated is False


def test_token_limit_below_at_and_above_for_chunks_and_queries():
    # max_seq_length=5 means at most 3 words + 2 special tokens.
    embedder = LocalEmbedder(model=_FakeModel(dim=4, max_seq_length=5))

    below = _sample_chunk("c-below", "d1", "hr.pdf", 1, "one two")
    at_limit = _sample_chunk("c-at", "d1", "hr.pdf", 1, "one two three")
    above = _sample_chunk("c-above", "d1", "hr.pdf", 1, "one two three four")

    embedded = embedder.embed_chunks([below, at_limit])
    assert [item.token_count for item in embedded] == [4, 5]
    assert embedder.embed_query("one two three").shape == (4,)

    with pytest.raises(TokenLimitExceededError, match="max_seq_length"):
        embedder.embed_chunks([above])
    with pytest.raises(TokenLimitExceededError, match="max_seq_length"):
        embedder.embed_query("one two three four")


def test_model_load_failure_is_deterministic_without_network(monkeypatch):
    fake_st_module = types.SimpleNamespace()

    def _fail_load(name, **kwargs):
        raise OSError("model not found in cache")

    fake_st_module.SentenceTransformer = _fail_load
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_module)

    embedder = LocalEmbedder(model_name="missing/model", offline_mode=True)
    with pytest.raises(EmbeddingError, match="offline mode"):
        embedder.load()


def test_requested_revision_is_passed_to_loader_and_verified(monkeypatch):
    captured: dict[str, object] = {}
    expected_rev = "a" * 40
    wrong_rev = "b" * 40
    fake_st_module = types.SimpleNamespace()

    def _load_matching(name, **kwargs):
        captured["kwargs"] = kwargs
        return _FakeModel(dim=4, tokenizer_path=f"/cache/snapshots/{expected_rev}")

    fake_st_module.SentenceTransformer = _load_matching
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_module)

    embedder = LocalEmbedder(
        model_name="org/model", model_revision=expected_rev, offline_mode=True
    )
    assert embedder.model_revision == expected_rev
    assert captured["kwargs"]["revision"] == expected_rev
    assert captured["kwargs"]["local_files_only"] is True

    def _load_wrong(name, **kwargs):
        return _FakeModel(dim=4, tokenizer_path=f"/cache/snapshots/{wrong_rev}")

    fake_st_module.SentenceTransformer = _load_wrong
    bad_embedder = LocalEmbedder(
        model_name="org/model", model_revision=expected_rev, offline_mode=True
    )
    with pytest.raises(EmbeddingError, match="resolved to"):
        bad_embedder.load()


def test_conservative_model_compatibility_and_norm_validation():
    assert_models_compatible("m", "rev-1", "m", "rev-1")
    with pytest.raises(ModelCompatibilityError):
        assert_models_compatible("m", "rev-1", "m", None)
    with pytest.raises(ModelCompatibilityError):
        assert_models_compatible("m", None, "m", "rev-1")
    with pytest.raises(ModelCompatibilityError):
        assert_models_compatible("m", None, "m", None)
    with pytest.raises(ModelCompatibilityError):
        assert_models_compatible("m", "rev-1", "m", "rev-2")
    with pytest.raises(ValueError, match="L2 norm"):
        validate_embedding_vector([2.0, 0.0], normalized=True)


@pytest.mark.integration
def test_real_model_embeds_text_with_384_dimensions():
    embedder = LocalEmbedder(model_name=DEFAULT_MODEL_NAME, normalize_embeddings=True)

    vec = embedder.embed_text("Full-time employees receive 18 days of paid annual leave.")

    assert embedder.embedding_dimension == 384
    assert embedder.max_seq_length == 256
    assert vec.shape == (384,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)
