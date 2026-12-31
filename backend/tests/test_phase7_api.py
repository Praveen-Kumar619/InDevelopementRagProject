"""Phase 7 FastAPI backend, persistent conversations, security & live E2E tests."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import AppSettings
from app.embeddings.embedder import LocalEmbedder
from app.generation.ollama_client import OllamaClient, OllamaResponse
from app.main import create_app
from app.api.dependencies import AppContainer
from app.security.auth import LocalJWTAuthProvider
from app.security.exceptions import AuthorizationError
from app.security.repository import (
    SecurityRepository,
    provision_runtime_login,
    verify_restricted_runtime_connection,
)
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import PgVectorStore, connect_pgvector

_DEV_SECRET = "k" * 48


def _make_runtime_url(admin_url: str, role_name: str, password: str) -> str:
    from urllib.parse import urlparse, urlunparse

    p = urlparse(admin_url)
    host_port = f"{p.hostname}:{p.port}" if p.port else (p.hostname or "127.0.0.1")
    netloc = f"{role_name}:{password}@{host_port}"
    return urlunparse((p.scheme, netloc, p.path, p.params, p.query, p.fragment))


def test_app_startup_refuses_missing_app_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://rag_user:pw@127.0.0.1:5432/rag_db")
    with pytest.raises(AuthorizationError, match="APP_DATABASE_URL"):
        create_app()


@pytest.mark.integration
@pytest.mark.postgres
def test_phase7_api_end_to_end_security_persistence_and_evaluations(tmp_path: Path) -> None:
    db_url = os.environ.get("TEST_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_DATABASE_URL not set.")

    hr_doc = tmp_path / "exec_policy.txt"
    hr_doc.write_text("Executive Policy\nPrincipal engineer bonus target is 185000 EUR.\n", encoding="utf-8")
    embedder = LocalEmbedder(offline_mode=True)
    schema = f"rag_p7_{uuid.uuid4().hex[:12]}"
    rt_role = f"rag_p7rt_{uuid.uuid4().hex[:8]}"
    rt_pw = f"P7!{uuid.uuid4().hex[:12]}"

    admin_conn = connect_pgvector(db_url)
    try:
        with admin_conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema}";')
            cur.execute(f'SET search_path TO "{schema}", public;')
        apply_migrations(admin_conn, dry_run=False)
        provision_runtime_login(admin_conn, role_name=rt_role, password=rt_pw, schema_name=schema)

        # Seed tenants, users, group, and restricted doc using owner bootstrap connection.
        sec_admin = SecurityRepository(admin_conn)
        sec_admin.create_tenant("t-a", "Acme Corp")
        sec_admin.create_tenant("t-b", "Globex Corp")
        sec_admin.create_local_user("u-admin", "admin@acme.local", "AdminPass123!")
        sec_admin.create_local_user("u-hr", "hr@acme.local", "HrPass123!")
        sec_admin.create_local_user("u-emp", "emp@acme.local", "EmpPass123!")
        sec_admin.create_local_user("u-aud", "aud@acme.local", "AudPass123!")
        sec_admin.create_local_user("u-b", "user@globex.local", "BPass123!")
        sec_admin.add_membership("t-a", "u-admin", "tenant_admin")
        sec_admin.add_membership("t-a", "u-hr", "knowledge_reader")
        sec_admin.add_membership("t-a", "u-emp", "knowledge_reader")
        sec_admin.add_membership("t-a", "u-aud", "auditor")
        sec_admin.add_membership("t-b", "u-b", "knowledge_reader")
        sec_admin.add_group("t-a", "grp-hr", "HR")
        sec_admin.add_user_to_group("t-a", "grp-hr", "u-hr")

        r_doc = PgVectorStore(admin_conn).ingest_file(hr_doc, embedder, tenant_id="t-a", retrieval_profile="default")
        sec_admin.set_document_acl(
            tenant_id="t-a",
            document_id=r_doc.document_id,
            document_version=1,
            principal_type="group",
            principal_id="grp-hr",
        )

        # Fake Ollama for fast deterministic API security testing.
        class _FakeOllama:
            model = "fake-local"
            def is_available(self) -> bool:
                return True
            def chat(self, messages, temperature=0.0, num_predict=512, **kwargs):
                for m in messages:
                    c = m.get("content", "")
                    if "<source" in c and "185000" in c.split("Question:", 1)[0]:
                        return OllamaResponse(
                            text="Principal engineer bonus target is 185000 EUR [S1].",
                            model="fake-local",
                            total_duration_ms=1.0,
                        )
                return OllamaResponse(
                    text="I could not find enough information in the provided documents to answer this question.",
                    model="fake-local",
                    total_duration_ms=1.0,
                )

        rt_url = _make_runtime_url(db_url, rt_role, rt_pw)

        def _open_rt():
            c = connect_pgvector(rt_url)
            with c.cursor() as cur:
                cur.execute(f'SET search_path TO "{schema}", public;')
            verify_restricted_runtime_connection(c)
            return c

        def _open_auth():
            c = connect_pgvector(db_url)
            with c.cursor() as cur:
                cur.execute(f'SET search_path TO "{schema}", public;')
            return c

        settings = AppSettings(
            app_database_url=rt_url,
            local_dev_auth_enabled=True,
            jwt_signing_secret=_DEV_SECRET,
            enable_llm_evidence_grading=False,
            enable_llm_grounding_check=False,
        )
        container = AppContainer(
            settings,
            embedder=embedder,
            ollama_client=_FakeOllama(),
            auth_provider=LocalJWTAuthProvider(signing_secret=_DEV_SECRET, enabled=True),
            verify_db_on_init=True,
            conn_factory=_open_rt,
            auth_conn_factory=_open_auth,
        )
        client = TestClient(create_app(container=container, settings=settings))

        # 1. Health endpoints
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["restricted_runtime_role"] is True

        # 2. Invalid login rejected; valid logins succeed
        assert client.post("/api/v1/auth/login", json={"email": "hr@acme.local", "password": "wrong"}).status_code == 401
        tok_hr = client.post("/api/v1/auth/login", json={"email": "hr@acme.local", "password": "HrPass123!"}).json()["access_token"]
        tok_emp = client.post("/api/v1/auth/login", json={"email": "emp@acme.local", "password": "EmpPass123!"}).json()["access_token"]
        tok_aud = client.post("/api/v1/auth/login", json={"email": "aud@acme.local", "password": "AudPass123!"}).json()["access_token"]
        tok_adm = client.post("/api/v1/auth/login", json={"email": "admin@acme.local", "password": "AdminPass123!"}).json()["access_token"]
        tok_b = client.post("/api/v1/auth/login", json={"email": "user@globex.local", "password": "BPass123!"}).json()["access_token"]

        h_hr = {"Authorization": f"Bearer {tok_hr}", "X-Tenant-Id": "t-a"}
        h_emp = {"Authorization": f"Bearer {tok_emp}", "X-Tenant-Id": "t-a"}
        h_aud = {"Authorization": f"Bearer {tok_aud}", "X-Tenant-Id": "t-a"}
        h_adm = {"Authorization": f"Bearer {tok_adm}", "X-Tenant-Id": "t-a"}
        h_b = {"Authorization": f"Bearer {tok_b}", "X-Tenant-Id": "t-b"}

        # Cross-tenant header spoofing blocked!
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_hr}", "X-Tenant-Id": "t-b"}).status_code == 403

        # 3. Document listing & source viewer ACLs
        assert len(client.get("/api/v1/documents", headers=h_hr).json()) == 1
        assert client.get("/api/v1/documents", headers=h_emp).json() == []
        page_ok = client.get(f"/api/v1/documents/{r_doc.document_id}/versions/1/pages/1", headers=h_hr)
        assert page_ok.status_code == 200 and "185000" in page_ok.json()["text"]
        assert client.get(f"/api/v1/documents/{r_doc.document_id}/versions/1/pages/1", headers=h_emp).status_code == 403

        # 4. Secure LangGraph chat & persistent conversations
        chat_hr = client.post("/api/v1/chat/query", json={"query": "What is the principal engineer bonus target?"}, headers=h_hr)
        assert chat_hr.status_code == 200
        body = chat_hr.json()
        assert body["status"] == "answered"
        assert "185000" in body["answer"]
        assert len(body["citations"]) == 1
        conv_id = body["conversation_id"]

        # Employee asks same question -> abstains!
        chat_emp = client.post("/api/v1/chat/query", json={"query": "What is the principal engineer bonus target?"}, headers=h_emp)
        assert chat_emp.status_code == 200
        assert chat_emp.json()["status"] == "insufficient_evidence"
        assert "185000" not in chat_emp.json()["answer"]

        # Conversation ownership enforced (employee & tenant B cannot read HR conversation!)
        assert client.get(f"/api/v1/conversations/{conv_id}", headers=h_hr).status_code == 200
        assert client.get(f"/api/v1/conversations/{conv_id}", headers=h_emp).status_code == 404
        assert client.get(f"/api/v1/conversations/{conv_id}", headers=h_b).status_code == 404

        # 5. Revoking ACL suppresses saved conversation answer & denies citation page!
        rev = client.delete(
            f"/api/v1/documents/{r_doc.document_id}/acl",
            params={"document_version": 1, "principal_type": "group", "principal_id": "grp-hr", "permission": "read"},
            headers=h_adm,
        )
        assert rev.status_code == 200 and rev.json()["deleted"] == 1
        conv_after = client.get(f"/api/v1/conversations/{conv_id}", headers=h_hr).json()
        asst_msgs = [m for m in conv_after["messages"] if m["role"] == "assistant"]
        assert asst_msgs[0]["suppressed"] is True
        assert "185000" not in asst_msgs[0]["content"]
        assert asst_msgs[0]["citations"] == []
        assert client.get(f"/api/v1/documents/{r_doc.document_id}/versions/1/pages/1", headers=h_hr).status_code == 403

        # 6. Audit logs protected (reader 403, auditor 200)
        assert client.get("/api/v1/audit/events", headers=h_emp).status_code == 403
        assert client.get("/api/v1/audit/events", headers=h_aud).status_code == 200

        # 7. Real evaluation dashboard summary
        eval_res = client.get("/api/v1/evaluations/summary", headers=h_hr)
        assert eval_res.status_code == 200
        assert eval_res.json()["approved_modern_baseline_present"] is False
    finally:
        with admin_conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE;')
            cur.execute(f'DROP ROLE IF EXISTS "{rt_role}";')
        admin_conn.commit()
        admin_conn.close()

