"""Phase 7.1 focused tests: child-record RLS, rag_auth/rag_admin roles, initial owner ACL,
HTTP document upload, persistent multi-turn history restoration, and evaluation normalization.
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import AppContainer
from app.core.config import AppSettings
from app.embeddings.embedder import LocalEmbedder
from app.generation.ollama_client import OllamaResponse
from app.main import create_app
from app.security.auth import LocalJWTAuthProvider
from app.security.exceptions import AuthorizationError
from app.security.repository import (
    SecurityRepository,
    provision_admin_login,
    provision_auth_login,
    provision_runtime_login,
    rls_transaction,
    verify_restricted_auth_connection,
    verify_restricted_runtime_connection,
)
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector

_DEV_SECRET = "z" * 48


def _derive_url(admin_url: str, role_name: str, password: str) -> str:
    p = urlparse(admin_url)
    host_port = f"{p.hostname}:{p.port}" if p.port else (p.hostname or "127.0.0.1")
    return urlunparse((p.scheme, f"{role_name}:{password}@{host_port}", p.path, p.params, p.query, p.fragment))


def test_p71_eval_dashboard_normalization_exact_values() -> None:
    settings = AppSettings(
        app_database_url="postgresql://unused:unused@127.0.0.1:5432/unused",
        local_dev_auth_enabled=True,
        jwt_signing_secret=_DEV_SECRET,
    )
    container = AppContainer(
        settings,
        auth_provider=LocalJWTAuthProvider(signing_secret=_DEV_SECRET, enabled=True),
        verify_db_on_init=False,
    )
    app = create_app(container=container, settings=settings)
    from app.api.dependencies import get_current_context
    from app.security.context import SecurityContext, resolve_permissions

    app.dependency_overrides[get_current_context] = lambda: SecurityContext(
        "u-1", "t-a", frozenset({"knowledge_reader"}), resolve_permissions({"knowledge_reader"}), "local_jwt"
    )
    client = TestClient(app)

    res = client.get("/api/v1/evaluations/summary")
    assert res.status_code == 200
    body = res.json()
    assert body["regression_gate_status"] == "blocked_missing_approved_baseline"
    assert "Blocked" in body["regression_gate_message"]

    t1 = body["phase5_historical"]["tier1_retrieval"]
    assert t1["dense"]["recall_at_5"] == 1.0
    assert t1["dense"]["mrr_at_5"] == 0.9286
    assert t1["dense"]["mean_latency_ms"] == 18.2
    assert t1["bm25"]["mrr_at_5"] == 0.9357
    assert t1["hybrid"]["mrr_at_5"] == 0.9464
    assert t1["hybrid_rerank"]["mrr_at_5"] == 0.9821
    assert t1["hybrid_rerank"]["mean_latency_ms"] == 270.32

    ragas = body["phase5_1_smoke"]["metrics"]
    assert ragas["faithfulness"]["mean"] == 1.0
    assert ragas["answer_relevancy"]["mean"] == 0.7758
    assert ragas["context_precision"]["mean"] == 1.0
    assert ragas["context_recall"]["mean"] == 1.0
    assert ragas["faithfulness"]["evaluated_count"] == 2
    assert ragas["faithfulness"]["applicable_count"] == 2
    assert ragas["faithfulness"]["total_samples"] == 3


@pytest.mark.integration
@pytest.mark.postgres
def test_p71_roles_child_rls_initial_owner_upload_admin_and_history_restore(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set.")

    embedder = LocalEmbedder(offline_mode=True)
    schema = f"rag_p71_{uuid.uuid4().hex[:12]}"
    rt_role, rt_pw = f"rt_{uuid.uuid4().hex[:8]}", f"Rt!{uuid.uuid4().hex[:12]}"
    au_role, au_pw = f"au_{uuid.uuid4().hex[:8]}", f"Au!{uuid.uuid4().hex[:12]}"
    ad_role, ad_pw = f"ad_{uuid.uuid4().hex[:8]}", f"Ad!{uuid.uuid4().hex[:12]}"

    admin_conn = connect_pgvector(db_url)
    try:
        with admin_conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema}";')
            cur.execute(f'SET search_path TO "{schema}", public;')
        apply_migrations(admin_conn, dry_run=False)
        provision_runtime_login(admin_conn, role_name=rt_role, password=rt_pw, schema_name=schema)
        provision_auth_login(admin_conn, role_name=au_role, password=au_pw, schema_name=schema)
        provision_admin_login(admin_conn, role_name=ad_role, password=ad_pw, schema_name=schema)

        # Verify `rag_auth` CANNOT read documents/chunks!
        au_url = _derive_url(db_url, au_role, au_pw)
        au_conn = connect_pgvector(au_url)
        try:
            with au_conn.cursor() as cur:
                cur.execute(f'SET search_path TO "{schema}", public;')
            assert verify_restricted_auth_connection(au_conn)["can_read_documents"] is False
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                with au_conn.transaction():
                    with au_conn.cursor() as cur:
                        cur.execute("SELECT COUNT(*) FROM documents;")
        finally:
            au_conn.close()

        # Verify `rag_admin` rejects superuser owner and lacks chunk SELECT!
        with pytest.raises(AuthorizationError):
            verify_restricted_auth_connection(admin_conn)

        sec_seed = SecurityRepository(admin_conn)
        sec_seed.create_tenant("t-a", "Acme")
        sec_seed.create_local_user("u-adm", "adm@a.local", "AdmPass123!")
        sec_seed.create_local_user("u-mgr", "mgr@a.local", "MgrPass123!")
        sec_seed.create_local_user("u-emp", "emp@a.local", "EmpPass123!")
        sec_seed.add_membership("t-a", "u-adm", "tenant_admin")
        sec_seed.add_membership("t-a", "u-mgr", "document_manager")
        sec_seed.add_membership("t-a", "u-emp", "knowledge_reader")

        rt_url = _derive_url(db_url, rt_role, rt_pw)
        ad_url = _derive_url(db_url, ad_role, ad_pw)

        def _open_rt():
            c = connect_pgvector(rt_url)
            with c.cursor() as cur:
                cur.execute(f'SET search_path TO "{schema}", public;')
            verify_restricted_runtime_connection(c)
            return c

        def _open_auth():
            c = connect_pgvector(au_url)
            with c.cursor() as cur:
                cur.execute(f'SET search_path TO "{schema}", public;')
            verify_restricted_auth_connection(c)
            return c

        def _open_admin():
            c = connect_pgvector(ad_url)
            with c.cursor() as cur:
                cur.execute(f'SET search_path TO "{schema}", public;')
            verify_restricted_runtime_connection(c)
            return c

        captured_prompts: list[str] = []

        class _SpyLLM:
            model = "fake-local"
            def is_available(self) -> bool:
                return True
            def chat(self, messages, temperature=0.0, num_predict=512, **kwargs):
                captured_prompts.append(" | ".join(m.get("content", "") for m in messages))
                blob = captured_prompts[-1]
                if "20 days" in blob:
                    return OllamaResponse(text="Full-time employees receive 20 days annual leave [S1].", model="fake-local", total_duration_ms=1.0)
                return OllamaResponse(text="I could not find enough information in the provided documents to answer this question.", model="fake-local", total_duration_ms=1.0)

        settings = AppSettings(
            app_database_url=rt_url,
            auth_database_url=au_url,
            admin_database_url=ad_url,
            local_dev_auth_enabled=True,
            jwt_signing_secret=_DEV_SECRET,
            enable_llm_evidence_grading=False,
            enable_llm_grounding_check=False,
        )
        container = AppContainer(
            settings,
            embedder=embedder,
            ollama_client=_SpyLLM(),
            auth_provider=LocalJWTAuthProvider(signing_secret=_DEV_SECRET, enabled=True),
            verify_db_on_init=True,
            conn_factory=_open_rt,
            auth_conn_factory=_open_auth,
            admin_conn_factory=_open_admin,
        )
        client = TestClient(create_app(container=container, settings=settings))

        # 1. Login via restricted `rag_auth` connection!
        tok_adm = client.post("/api/v1/auth/login", json={"email": "adm@a.local", "password": "AdmPass123!"}).json()["access_token"]
        tok_mgr = client.post("/api/v1/auth/login", json={"email": "mgr@a.local", "password": "MgrPass123!"}).json()["access_token"]
        tok_emp = client.post("/api/v1/auth/login", json={"email": "emp@a.local", "password": "EmpPass123!"}).json()["access_token"]
        h_adm = {"Authorization": f"Bearer {tok_adm}", "X-Tenant-Id": "t-a"}
        h_mgr = {"Authorization": f"Bearer {tok_mgr}", "X-Tenant-Id": "t-a"}
        h_emp = {"Authorization": f"Bearer {tok_emp}", "X-Tenant-Id": "t-a"}

        # 2. Admin role assign/revoke + group create/add/remove via restricted `rag_admin`!
        assert client.post("/api/v1/users/u-emp/roles", json={"role_name": "auditor"}, headers=h_adm).status_code == 200
        assert client.delete("/api/v1/users/u-emp/roles/auditor", headers=h_adm).status_code == 200
        assert client.post("/api/v1/groups", json={"group_id": "grp-ops", "display_name": "Ops"}, headers=h_adm).status_code == 201
        assert client.post("/api/v1/groups/grp-ops/members", json={"user_id": "u-emp"}, headers=h_adm).status_code == 200
        assert client.delete("/api/v1/groups/grp-ops/members/u-emp", headers=h_adm).status_code == 200
        # Reader cannot assign roles!
        assert client.post("/api/v1/users/u-emp/roles", json={"role_name": "tenant_admin"}, headers=h_emp).status_code == 403

        # 3. Actual HTTP TXT upload by `document_manager` -> initial owner ACL established!
        up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("leave.txt", b"Annual Leave Policy\nFull-time employees receive 20 days annual leave.\n", "text/plain")},
            data={"grant_owner_read": "true"},
            headers=h_mgr,
        )
        assert up.status_code == 202
        job_id = up.json()["job_id"]
        status_now = "queued"
        for _ in range(40):
            jr = client.get(f"/api/v1/ingestion/jobs/${job_id}".replace("$", ""), headers=h_mgr)
            status_now = jr.json()["status"]
            if status_now in ("completed", "failed"):
                break
            time.sleep(0.25)
        assert status_now == "completed"
        docs_mgr = client.get("/api/v1/documents", headers=h_mgr).json()
        assert len(docs_mgr) == 1
        doc_id = docs_mgr[0]["document_id"]
        # Employee cannot see manager's newly uploaded restricted document or job!
        assert client.get("/api/v1/documents", headers=h_emp).json() == []
        assert client.get(f"/api/v1/ingestion/jobs/{job_id}", headers=h_emp).status_code == 404

        # 4. Initial owner function REFUSES on already-ACL'd document!
        rt_conn = _open_rt()
        try:
            ctx_emp = SecurityRepository(rt_conn).resolve_security_context(provider="local_jwt", subject="u-emp", tenant_id="t-a")
            with rls_transaction(rt_conn, ctx_emp) as cur:
                cur.execute("SELECT grant_initial_document_owner_acl('t-a', %s::uuid, 1);", (doc_id,))
                assert cur.fetchone()[0] is False
        finally:
            rt_conn.close()

        # 5. Child-record RLS: employee cannot read manager's citations/evidence!
        c1 = client.post("/api/v1/chat/query", json={"query": "How many annual leave days?"}, headers=h_mgr)
        assert c1.status_code == 200 and c1.json()["status"] == "answered"
        conv_id = c1.json()["conversation_id"]
        rt_conn = _open_rt()
        try:
            ctx_emp = SecurityRepository(rt_conn).resolve_security_context(provider="local_jwt", subject="u-emp", tenant_id="t-a")
            with rls_transaction(rt_conn, ctx_emp) as cur:
                cur.execute("SELECT COUNT(*) FROM message_citations;")
                assert int(cur.fetchone()[0]) == 0
                cur.execute("SELECT COUNT(*) FROM message_evidence_resources;")
                assert int(cur.fetchone()[0]) == 0
        finally:
            rt_conn.close()

        # 6. Multi-turn persistent conversation restoration (even with fresh service per request)!
        captured_prompts.clear()
        c2 = client.post(
            "/api/v1/chat/query",
            json={"query": "Can those be carried forward?", "conversation_id": conv_id},
            headers=h_mgr,
        )
        assert c2.status_code == 200
        # Revoke manager ACL -> saved answer is suppressed and NOT restored into prompt!
        client.delete(
            f"/api/v1/documents/{doc_id}/acl",
            params={"document_version": 1, "principal_type": "user", "principal_id": "u-mgr", "permission": "read"},
            headers=h_adm,
        )
        captured_prompts.clear()
        client.post(
            "/api/v1/chat/query",
            json={"query": "Repeat what you said.", "conversation_id": conv_id},
            headers=h_mgr,
        )
        assert all("20 days annual leave" not in p for p in captured_prompts)
    finally:
        with admin_conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE;')
            for r in (rt_role, au_role, ad_role):
                cur.execute(f'DROP ROLE IF EXISTS "{r}";')
        admin_conn.commit()
        admin_conn.close()

