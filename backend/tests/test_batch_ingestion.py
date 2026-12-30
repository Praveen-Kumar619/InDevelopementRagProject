"""Unit and integration tests for Milestone 14 mixed-format batch ingestion."""

import os
import uuid
from pathlib import Path

import pytest
from docx import Document

from app.embeddings.embedder import LocalEmbedder
from app.ingestion.batch_service import discover_files, ingest_directory
from app.ingestion.chunkers import ChunkerConfig
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector


def test_discover_files_is_deterministic_and_respects_recursive(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "c.txt").write_text("c", encoding="utf-8")

    top = discover_files(tmp_path, recursive=False)
    assert [p.name for p in top] == ["a.txt", "b.txt"]

    rec = discover_files(tmp_path, recursive=True)
    assert [p.name for p in rec] == ["a.txt", "b.txt", "c.txt"]


@pytest.mark.integration
@pytest.mark.postgres
def test_live_batch_ingestion_mixed_formats_and_continue_on_error(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    (tmp_path / "notes.txt").write_text("Employees get 18 days annual leave.", encoding="utf-8")
    doc = Document()
    doc.add_heading("Expenses", level=1)
    doc.add_paragraph("Submit expense claims within 30 days.")
    doc.save(str(tmp_path / "expenses.docx"))
    (tmp_path / "unsupported.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"corrupt pdf bytes")

    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_batch_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)

        summary = ingest_directory(
            tmp_path,
            store,
            embedder,
            tenant_id="batch-tenant",
            chunker_config=ChunkerConfig(strategy="token", max_tokens=180, token_overlap=24),
        )
        assert summary.total_discovered == 4
        assert summary.indexed_count == 2
        assert summary.unsupported_count == 1
        assert summary.failed_count == 1
        assert summary.skipped_count == 0

        # Second run should skip the 2 already-indexed files.
        summary2 = ingest_directory(
            tmp_path,
            store,
            embedder,
            tenant_id="batch-tenant",
            chunker_config=ChunkerConfig(strategy="token", max_tokens=180, token_overlap=24),
        )
        assert summary2.skipped_count == 2
        assert summary2.indexed_count == 0
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()
