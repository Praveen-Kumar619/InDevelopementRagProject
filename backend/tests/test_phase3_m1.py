"""Regression tests for Phase 3 Milestone 1 (evidence row matching, profile consistency, CLI)."""

import os
import uuid
from pathlib import Path

import pymupdf
import pytest

from app.embeddings.embedder import LocalEmbedder
from app.ingestion.benchmark import EvalQuestion, is_evidence_hit
from app.ingestion.document_loader import default_registry
from app.retrieval.vector_search import SearchResult
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, StorageError, connect_pgvector


def test_m1_row_specific_evidence_rejects_cross_row_false_positive() -> None:
    table_chunk = SearchResult(
        rank=1,
        score=0.92,
        chunk_id="t1:v1:p1:c1",
        document_id="t1",
        document_name="05_leave_entitlement_table.pdf",
        document_version=1,
        tenant_id="tenant-a",
        page_number=2,
        physical_page_number=1,
        source_unit_type="table",
        source_location="page 1, table 1",
        text=(
            "Columns: Employee Category | Annual Leave | Sick Leave\n"
            "Row 1: Employee Category: Full-time; Annual Leave: 18 days; Sick Leave: 10 days\n"
            "Row 2: Employee Category: Part-time; Annual Leave: 9 days; Sick Leave: 5 days"
        ),
    )
    # Cross-row mismatch: Part-time is on Row 2, 18 days is on Row 1 -> MUST be rejected.
    q_wrong_row = EvalQuestion(
        question_id="q-cross",
        split="eval",
        query="How many days of annual leave does a part-time employee receive?",
        expected_document="05_leave_entitlement_table.pdf",
        expected_substring="18 days",
        answerable=True,
        expected_row_context="Part-time",
    )
    assert is_evidence_hit(table_chunk, q_wrong_row) is False

    # Same-row match: Part-time and 9 days are both on Row 2 -> MUST pass.
    q_right_row = EvalQuestion(
        question_id="q-right",
        split="eval",
        query="How many days of annual leave does a part-time employee receive?",
        expected_document="05_leave_entitlement_table.pdf",
        expected_substring="9 days",
        answerable=True,
        expected_row_context="Part-time",
    )
    assert is_evidence_hit(table_chunk, q_right_row) is True


@pytest.mark.integration
@pytest.mark.postgres
def test_m1_profile_consistency_rejects_mixed_configs_under_same_profile(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL test.")

    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_textbox(pymupdf.Rect(50, 50, 500, 150), "Employees receive 18 days annual leave.", fontsize=11)
    doc.save(str(pdf_path))
    doc.close()

    embedder = LocalEmbedder(offline_mode=True)
    schema_name = f"rag_p3m1_{uuid.uuid4().hex[:12]}"
    conn = connect_pgvector(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema_name}";')
            cur.execute(f'SET search_path TO "{schema_name}", public;')
        apply_migrations(conn, dry_run=False)
        store = PgVectorStore(conn)

        reg_a = default_registry(extract_tables=True)
        reg_b = default_registry(extract_tables=False)
        store.ingest_file(pdf_path, embedder, tenant_id="t-m1", registry=reg_a, retrieval_profile="shared-prof")
        store.ingest_file(pdf_path, embedder, tenant_id="t-m1", registry=reg_b, retrieval_profile="shared-prof")

        q_vec = embedder.embed_query("annual leave")
        with pytest.raises(StorageError, match="Incompatible indexing configurations"):
            store.search_similar(
                q_vec,
                tenant_id="t-m1",
                model_name=embedder.model_name,
                model_revision=embedder.model_revision,
                retrieval_profile="shared-prof",
            )
    finally:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE;')
        conn.commit()
        conn.close()
