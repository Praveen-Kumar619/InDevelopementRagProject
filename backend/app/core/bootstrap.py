"""Controlled local development bootstrap CLI (provisions all 3 restricted DB roles + demo users).

Usage (PowerShell):
  $env:PYTHONPATH="backend"
  python -m app.core.bootstrap --app-password <pw> --auth-password <pw> --admin-password <pw> --demo-password <pw>
Never hardcodes real credentials in source code.
"""

from __future__ import annotations

import argparse
import os
import secrets

from app.security.repository import (
    SecurityRepository,
    provision_admin_login,
    provision_auth_login,
    provision_runtime_login,
)
from app.storage.migrations import apply_migrations
from app.storage.pgvector_store import connect_pgvector, get_database_url


def bootstrap_local(
    *,
    admin_db_url: str,
    runtime_role: str = "rag_app_login",
    runtime_password: str,
    auth_role: str = "rag_auth_login",
    auth_password: str | None = None,
    admin_role: str = "rag_admin_login",
    admin_password: str | None = None,
    tenant_id: str = "acme-corp",
    tenant_name: str = "Acme Enterprise",
    demo_password: str,
) -> dict[str, str]:
    conn = connect_pgvector(admin_db_url)
    try:
        apply_migrations(conn, dry_run=False)
        provision_runtime_login(conn, role_name=runtime_role, password=runtime_password)
        if auth_password:
            provision_auth_login(conn, role_name=auth_role, password=auth_password)
        if admin_password:
            provision_admin_login(conn, role_name=admin_role, password=admin_password)

        sec = SecurityRepository(conn)
        sec.create_tenant(tenant_id, tenant_name)
        sec.create_tenant("globex-corp", "Globex Corporation")

        users = [
            ("u-admin", "admin@acme.local", tenant_id, "tenant_admin"),
            ("u-manager", "manager@acme.local", tenant_id, "document_manager"),
            ("u-hr", "hr@acme.local", tenant_id, "knowledge_reader"),
            ("u-employee", "employee@acme.local", tenant_id, "knowledge_reader"),
            ("u-auditor", "auditor@acme.local", tenant_id, "auditor"),
            ("u-globex", "user@globex.local", "globex-corp", "knowledge_reader"),
        ]
        for uid, email, tid, role in users:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM users WHERE user_id = %s;", (uid,))
                exists = cur.fetchone() is not None
            if not exists:
                sec.create_local_user(uid, email, demo_password)
            sec.add_membership(tid, uid, role)

        sec.add_group(tenant_id, "grp-hr", "HR Authorized")
        sec.add_user_to_group(tenant_id, "grp-hr", "u-hr")
        return {
            "runtime_role": runtime_role,
            "auth_role": auth_role if auth_password else "(skipped)",
            "admin_role": admin_role if admin_password else "(skipped)",
            "tenant_id": tenant_id,
            "jwt_secret_hint": secrets.token_urlsafe(32),
        }
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap local dev DB roles, tenant, and demo users safely.")
    parser.add_argument("--database-url", default=None, help="Migration/owner PostgreSQL URL.")
    parser.add_argument("--runtime-role", default="rag_app_login")
    parser.add_argument("--app-password", required=True, help="Password for restricted runtime login role.")
    parser.add_argument("--auth-role", default="rag_auth_login")
    parser.add_argument("--auth-password", required=True, help="Password for restricted auth login role.")
    parser.add_argument("--admin-role", default="rag_admin_login")
    parser.add_argument("--admin-password", required=True, help="Password for restricted admin login role.")
    parser.add_argument("--demo-password", required=True, help="Password for local demo users.")
    parser.add_argument("--tenant-id", default="acme-corp")
    args = parser.parse_args()

    url = get_database_url(args.database_url or os.environ.get("MIGRATION_DATABASE_URL"))
    info = bootstrap_local(
        admin_db_url=url,
        runtime_role=args.runtime_role,
        runtime_password=args.app_password,
        auth_role=args.auth_role,
        auth_password=args.auth_password,
        admin_role=args.admin_role,
        admin_password=args.admin_password,
        tenant_id=args.tenant_id,
        demo_password=args.demo_password,
    )
    print(f"Bootstrapped tenant '{info['tenant_id']}' with roles: runtime={info['runtime_role']}, auth={info['auth_role']}, admin={info['admin_role']}.")
    print("Demo emails: admin@acme.local, manager@acme.local, hr@acme.local, employee@acme.local, auditor@acme.local, user@globex.local")


if __name__ == "__main__":
    main()
