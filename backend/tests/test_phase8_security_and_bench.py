"""Phase 8 tests: ownership closure (migration 013), IR metrics & deterministic corpus generator."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest

from app.benchmarking.corpus import generate_benchmark_corpus
from app.benchmarking.metrics import (
    hit_rate_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.embeddings.embedder import LocalEmbedder
from app.security.repository import (
    SecurityRepository,
    provision_runtime_login,
    rls_transaction,
)
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector


def test_p8_ir_metrics_exact_values() -> None:
    rel = {"d2", "d4"}
    ret = ["d1", "d2", "d3", "d4", "d5"]
    assert precision_at_k(ret, rel, 3) == pytest.approx(1 / 3)
    assert recall_at_k(ret, rel, 3) == pytest.approx(0.5)
    assert recall_at_k(ret, rel, 5) == pytest.approx(1.0)
    assert hit_rate_at_k(ret, rel, 3) == 1.0
    assert hit_rate_at_k(["d1", "d3"], rel, 2) == 0.0
    assert reciprocal_rank(ret, rel, 5) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(ret, rel, 5) < 1.0
    assert ndcg_at_k(["d2", "d4", "d1"], rel, 3) == pytest.approx(1.0)
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0


def test_p8_corpus_generator_deterministic(tmp_path: Path) -> None:
    s1, q1 = generate_benchmark_corpus(tmp_path / "a", num_docs=12, seed=7)
    s2, q2 = generate_benchmark_corpus(tmp_path / "b", num_docs=12, seed=7)
    assert [x.checksum for x in s1] == [x.checksum for x in s2]
    assert [q.query for q in q1] == [q.query for q in q2]


@pytest.mark.integration
@pytest.mark.postgres
def test_p8_ownership_closure_blocks_acl_empty_and_revoked_claims(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set.")

    doc_path = tmp_path / "secret.txt"
    doc_path.write_text("Top Secret\nBoard merger valuation is 42M EUR.\n", encoding="utf-8")
    embedder = LocalEmbedder(offline_mode=True)
    schema = f"rag_p8own_{uuid.uuid4().hex[:10]}"
    rt_role, rt_pw = f"p8rt_{uuid.uuid4().hex[:8]}", f"P8!{uuid.uuid4().hex[:12]}"

    admin_conn = connect_pgvector(db_url)
    rt_conn = None
    try:
        with admin_conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema}";')
            cur.execute(f'SET search_path TO "{schema}", public;')
        apply_migrations(admin_conn, dry_run=False)
        provision_runtime_login(admin_conn, role_name=rt_role, password=rt_pw, schema_name=schema)

        sec = SecurityRepository(admin_conn)
        sec.create_tenant("t-a", "Acme")
        sec.create_tenant("t-b", "Globex")
        sec.create_local_user("u-creator", "c@a.local", "Pass1234!")
        sec.create_local_user("u-attacker", "x@a.local", "Pass1234!")
        sec.create_local_user("u-b", "b@b.local", "Pass1234!")
        sec.add_membership("t-a", "u-creator", "document_manager")
        sec.add_membership("t-a", "u-attacker", "document_manager")
        sec.add_membership("t-b", "u-b", "document_manager")

        r = PgVectorStore(admin_conn).ingest_file(doc_path, embedder, tenant_id="t-a", retrieval_profile="default")

        from urllib.parse import urlparse, urlunparse
        p = urlparse(db_url)
        rt_url = urlunparse((p.scheme, f"{rt_role}:{rt_pw}@{p.hostname}:{p.port or 5432}", p.path, p.params, p.query, p.fragment))
        rt_conn = connect_pgvector(rt_url)
        with rt_conn.cursor() as cur:
            cur.execute(f'SET search_path TO "{schema}", public;')

        sec_rt = SecurityRepository(rt_conn)
        ctx_creator = sec_rt.resolve_security_context(provider="local_jwt", subject="u-creator", tenant_id="t-a")
        ctx_attacker = sec_rt.resolve_security_context(provider="local_jwt", subject="u-attacker", tenant_id="t-a")
        ctx_b = sec_rt.resolve_security_context(provider="local_jwt", subject="u-b", tenant_id="t-b")

        # 1. Legacy 3-arg function ALWAYS fails closed!
        with rls_transaction(rt_conn, ctx_attacker) as cur:
            cur.execute("SELECT grant_initial_document_owner_acl('t-a', %s::uuid, 1);", (r.document_id,))
            assert cur.fetchone()[0] is False

        # 2. Attacker with an UNRELATED active processing job CANNOT claim an ACL-empty doc!
        unrelated_job = str(uuid.uuid4())
        with admin_conn.transaction():
            with admin_conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO ingestion_jobs (job_id, tenant_id, user_id, filename, file_format, retrieval_profile, status) "
                    "VALUES (%s, 't-a', 'u-attacker', 'other.txt', 'txt', 'default', 'processing');",
                    (unrelated_job,),
                )
        with rls_transaction(rt_conn, ctx_attacker) as cur:
            cur.execute(
                "SELECT grant_initial_document_owner_acl('t-a', %s::uuid, 1, %s::uuid);",
                (r.document_id, unrelated_job),
            )
            assert cur.fetchone()[0] is False

        # 3. Even creator with a bound job in a LATER transaction CANNOT claim an already-committed doc!
        real_job = str(uuid.uuid4())
        with admin_conn.transaction():
            with admin_conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO ingestion_jobs (job_id, tenant_id, user_id, filename, file_format, retrieval_profile, status, document_id, document_version) "
                    "VALUES (%s, 't-a', 'u-creator', 'secret.txt', 'txt', 'default', 'processing', %s::uuid, 1);",
                    (real_job, r.document_id),
                )
        with rls_transaction(rt_conn, ctx_creator) as cur:
            cur.execute(
                "SELECT grant_initial_document_owner_acl('t-a', %s::uuid, 1, %s::uuid);",
                (r.document_id, real_job),
            )
            assert cur.fetchone()[0] is False

        # 3b. Direct modification of `document_ingestion_claims` by `rag_runtime` is DENIED!
        import psycopg
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            with rls_transaction(rt_conn, ctx_attacker) as cur:
                cur.execute(
                    "UPDATE document_ingestion_claims SET creator_user_id = 'u-attacker' WHERE tenant_id = 't-a';"
                )

        # 4. Cross-tenant claim ALWAYS fails!
        with rls_transaction(rt_conn, ctx_b) as cur:
            cur.execute(
                "SELECT grant_initial_document_owner_acl('t-a', %s::uuid, 1, %s::uuid);",
                (r.document_id, real_job),
            )
            assert cur.fetchone()[0] is False

        # 5. Revoke ACL down to 0 rows -> attacker STILL CANNOT re-claim even with bound job!
        sec.revoke_document_acl(
            tenant_id="t-a",
            document_id=r.document_id,
            document_version=1,
            principal_type="user",
            principal_id="u-creator",
        )
        atk_job = str(uuid.uuid4())
        with admin_conn.transaction():
            with admin_conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO ingestion_jobs (job_id, tenant_id, user_id, filename, file_format, retrieval_profile, status, document_id, document_version) "
                    "VALUES (%s, 't-a', 'u-attacker', 'secret.txt', 'txt', 'default', 'processing', %s::uuid, 1);",
                    (atk_job, r.document_id),
                )
        with rls_transaction(rt_conn, ctx_attacker) as cur:
            cur.execute(
                "SELECT grant_initial_document_owner_acl('t-a', %s::uuid, 1, %s::uuid);",
                (r.document_id, atk_job),
            )
            assert cur.fetchone()[0] is False

        # 6. Genuine SAME-transaction document creation + bound job + grant SUCCEEDS!
        new_doc_path = tmp_path / "owned_live.txt"
        new_doc_path.write_text("Live Owned Doc\nQuarterly target is 99 units.\n", encoding="utf-8")
        live_job = str(uuid.uuid4())
        with rls_transaction(rt_conn, ctx_creator) as cur:
            cur.execute(
                "INSERT INTO ingestion_jobs (job_id, tenant_id, user_id, filename, file_format, retrieval_profile, status) "
                "VALUES (%s, 't-a', 'u-creator', 'owned_live.txt', 'txt', 'default', 'processing');",
                (live_job,),
            )
            r_live = PgVectorStore(rt_conn).ingest_file(new_doc_path, embedder, tenant_id="t-a", retrieval_profile="default")
            cur.execute(
                "UPDATE ingestion_jobs SET document_id = %s, document_version = %s WHERE job_id = %s;",
                (r_live.document_id, r_live.document_version, live_job),
            )
            cur.execute(
                "SELECT grant_initial_document_owner_acl('t-a', %s::uuid, %s, %s::uuid);",
                (r_live.document_id, r_live.document_version, live_job),
            )
            assert cur.fetchone()[0] is True
    finally:
        if rt_conn is not None:
            rt_conn.close()
        with admin_conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE;')
            cur.execute(f'DROP ROLE IF EXISTS "{rt_role}";')
        admin_conn.commit()
        admin_conn.close()

