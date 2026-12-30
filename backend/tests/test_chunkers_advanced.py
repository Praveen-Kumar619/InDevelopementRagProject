"""Unit and real-tokenizer integration tests for Milestones 12 & 13 chunking."""

import os
import uuid
from pathlib import Path

import numpy as np
import pytest

from app.embeddings.embedder import LocalEmbedder
from app.ingestion.chunkers import ChunkerConfig, chunk_pages_with_strategy
from app.ingestion.pdf_loader import PageRecord
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector


def _page(text: str, page_number: int = 1) -> PageRecord:
    return PageRecord(
        document_name="policy.txt",
        page_number=page_number,
        total_pages=1,
        text=text,
        document_id="doc-chunk-test",
        content_hash="hash-123",
        document_version=1,
        tenant_id="tenant-c",
        file_format="txt",
        source_unit_type="line_range",
        source_location="lines 1-10",
    )


def test_token_aware_chunking_handles_unicode_long_words_and_overlap() -> None:
    text = (
        "Annual leave is 18 days per year. "
        "Café & résumé rules apply across international offices. "
        + ("supercalifragilisticexpialidocious" * 4)
        + " Final sentence concludes the policy."
    )

    def _subword_counter(s: str) -> int:
        # Simulate subword tokenization (~6 chars per token for long words) + 2 special tokens.
        return sum(max(1, (len(w) + 5) // 6) for w in s.split()) + 2

    cfg = ChunkerConfig(strategy="token", max_tokens=20, token_overlap=4)
    chunks = chunk_pages_with_strategy([_page(text)], cfg, token_counter=_subword_counter)

    assert len(chunks) >= 3
    assert all(c.chunking_strategy == "token" for c in chunks)
    assert all(c.token_count is not None and c.token_count <= 20 for c in chunks)
    assert "Final sentence concludes" in chunks[-1].text


def test_recursive_chunking_preserves_paragraph_structure() -> None:
    text = (
        "Section 1: Annual Leave\n\n"
        "Full-time employees receive 18 days of paid annual leave. "
        "Up to 6 unused days may carry over.\n\n"
        "Section 2: Sick Leave\n\n"
        "Employees receive 10 days of paid sick leave per year."
    )
    cfg = ChunkerConfig(strategy="recursive", max_tokens=28, token_overlap=0)
    chunks = chunk_pages_with_strategy([_page(text)], cfg)

    assert len(chunks) >= 2
    assert all(c.chunking_strategy == "recursive" for c in chunks)
    assert all(c.token_count is not None and c.token_count <= 28 for c in chunks)


def test_semantic_chunking_detects_topic_breakpoint_with_fake_embedder() -> None:
    text = (
        "Employees receive paid annual leave. "
        "Annual leave requires manager approval. "
        "Expense claims must be submitted within 30 days. "
        "Expense claims require supporting receipts."
    )

    class _TopicEmbedder:
        model_name = "fake-topic-embedder"

        def count_tokens(self, s: str) -> int:
            return len(s.split()) + 2

        def embed_batch(self, texts):
            vecs = []
            for t in texts:
                if "leave" in t.lower():
                    vecs.append(np.array([1.0, 0.0], dtype=np.float32))
                else:
                    vecs.append(np.array([0.0, 1.0], dtype=np.float32))
            return np.vstack(vecs)

    cfg = ChunkerConfig(
        strategy="semantic",
        max_tokens=40,
        token_overlap=0,
        min_chunk_tokens=3,
        semantic_similarity_threshold=0.5,
    )
    chunks = chunk_pages_with_strategy([_page(text)], cfg, embedder=_TopicEmbedder())
    assert len(chunks) == 2
    assert "annual leave" in chunks[0].text.lower()
    assert "expense claims" in chunks[1].text.lower()


@pytest.mark.integration
def test_real_tokenizer_all_strategies_fit_embedding_limit() -> None:
    embedder = LocalEmbedder(offline_mode=True)
    long_text = (
        "Enterprise security requires strict tenant isolation and content-hash deduplication. "
        * 35
    )
    page = _page(long_text)
    for strategy in ("fixed", "token", "recursive", "semantic"):
        cfg = ChunkerConfig(
            strategy=strategy,
            chunk_size=500,
            chunk_overlap=80,
            max_tokens=180,
            token_overlap=24,
        )
        chunks = chunk_pages_with_strategy([page], cfg, embedder=embedder)
        assert len(chunks) >= 2
        embedded = embedder.embed_chunks(chunks)
        assert all(not e.truncated for e in embedded)
        assert all((e.token_count or 0) <= (embedder.max_seq_length or 256) for e in embedded)


@pytest.mark.integration
@pytest.mark.postgres
def test_config_aware_deduplication_distinguishes_chunking_strategies(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    txt_path = tmp_path / "policy.txt"
    txt_path.write_text("Employees receive 18 days of paid annual leave per year.\n", encoding="utf-8")

    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_cfg_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)

        r1 = store.ingest_file(
            txt_path,
            embedder,
            tenant_id="cfg-tenant",
            chunker_config=ChunkerConfig(strategy="fixed"),
        )
        r2 = store.ingest_file(
            txt_path,
            embedder,
            tenant_id="cfg-tenant",
            chunker_config=ChunkerConfig(strategy="token", max_tokens=128, token_overlap=16),
        )
        r3 = store.ingest_file(
            txt_path,
            embedder,
            tenant_id="cfg-tenant",
            chunker_config=ChunkerConfig(strategy="token", max_tokens=128, token_overlap=16),
        )
        assert r1.status == "indexed"
        assert r2.status == "indexed"
        assert r3.status == "skipped"
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()
