"""PostgreSQL security repository, RLS transaction context, RBAC & document ACL resolver."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from collections.abc import Iterator
from typing import Any

from app.security.audit import AuditLogger
from app.security.context import (
    Permission,
    SecurityContext,
    require_can_assign_role,
    resolve_permissions,
)
from app.security.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ResourceAccessDeniedError,
)
from app.security.passwords import hash_password, verify_password

AuthorizedResource = tuple[str, int]  # (document_id, document_version)
_SAFE_ROLE_RE = re.compile(r"^[a-z_][a-z0-9_]{2,48}$")


def get_app_database_url(explicit_url: str | None = None, *, strict: bool = True) -> str:
    """Return the restricted runtime database URL (`APP_DATABASE_URL`).

    When `strict=True` (default), never silently falls back to `DATABASE_URL` or
    `MIGRATION_DATABASE_URL` so ordinary services cannot accidentally run as owner.
    """
    url = (explicit_url or os.environ.get("APP_DATABASE_URL") or "").strip()
    if not url and not strict:
        url = (os.environ.get("DATABASE_URL") or "").strip()
    if not url:
        raise AuthorizationError(
            "APP_DATABASE_URL is not configured; refusing to fall back to privileged DATABASE_URL."
        )
    return url


def verify_restricted_runtime_connection(conn: Any) -> dict[str, Any]:
    """Fail closed if a runtime DB connection has superuser, BYPASSRLS, or table-owner privileges."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT current_user, session_user, r.rolsuper, r.rolbypassrls, r.rolcreaterole, r.rolcreatedb
            FROM pg_roles r
            WHERE r.rolname = current_user;
            """
        )
        row = cur.fetchone()
        if row is None:
            raise AuthorizationError("Unable to verify PostgreSQL runtime role properties.")
        current_user, session_user, is_super, bypass_rls, create_role, create_db = row
        if is_super or bypass_rls or create_role or create_db:
            raise AuthorizationError(
                f"Database role '{current_user}' is over-privileged for ordinary runtime use."
            )
        cur.execute(
            """
            SELECT COUNT(*)
            FROM pg_tables
            WHERE schemaname = current_schema()
              AND tablename IN ('documents', 'document_pages', 'chunks', 'document_acls', 'security_audit_events')
              AND tableowner = current_user;
            """
        )
        owned_count = int(cur.fetchone()[0])
        if owned_count > 0:
            raise AuthorizationError(
                f"Database role '{current_user}' owns {owned_count} protected table(s); RLS would be bypassed."
            )
        return {
            "current_user": str(current_user),
            "session_user": str(session_user),
            "rolsuper": bool(is_super),
            "rolbypassrls": bool(bypass_rls),
            "owned_protected_tables": owned_count,
        }


def provision_runtime_login(
    admin_conn: Any,
    *,
    role_name: str,
    password: str,
    schema_name: str | None = None,
) -> None:
    """Bootstrap-only helper creating a restricted LOGIN role inheriting `rag_runtime`."""
    if not _SAFE_ROLE_RE.match(role_name):
        raise ValueError(f"Unsafe PostgreSQL role name: {role_name!r}")
    if len(password) < 8:
        raise ValueError("Runtime login password must be at least 8 characters.")
    with admin_conn.transaction():
        with admin_conn.cursor() as cur:
            from psycopg import sql

            cur.execute("SELECT current_schema();")
            target_schema = schema_name or str(cur.fetchone()[0])
            cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s;", (role_name,))
            if cur.fetchone() is None:
                stmt = sql.SQL(
                    "CREATE ROLE {role} LOGIN PASSWORD {pw} "
                    "NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS INHERIT;"
                ).format(role=sql.Identifier(role_name), pw=sql.Literal(password))
            else:
                stmt = sql.SQL(
                    "ALTER ROLE {role} LOGIN PASSWORD {pw} "
                    "NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS INHERIT;"
                ).format(role=sql.Identifier(role_name), pw=sql.Literal(password))
            cur.execute(stmt)
            cur.execute(sql.SQL("GRANT rag_runtime TO {role};").format(role=sql.Identifier(role_name)))
            cur.execute(
                sql.SQL("GRANT USAGE ON SCHEMA {sch} TO {role};").format(
                    sch=sql.Identifier(target_schema), role=sql.Identifier(role_name)
                )
            )


def _provision_scoped_login(
    admin_conn: Any, *, base_role: str, role_name: str, password: str, schema_name: str | None = None
) -> None:
    if not _SAFE_ROLE_RE.match(role_name):
        raise ValueError(f"Unsafe PostgreSQL role name: {role_name!r}")
    if len(password) < 8:
        raise ValueError("Login password must be at least 8 characters.")
    with admin_conn.transaction():
        with admin_conn.cursor() as cur:
            from psycopg import sql

            cur.execute("SELECT current_schema();")
            target_schema = schema_name or str(cur.fetchone()[0])
            cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s;", (role_name,))
            if cur.fetchone() is None:
                stmt = sql.SQL(
                    "CREATE ROLE {role} LOGIN PASSWORD {pw} "
                    "NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS INHERIT;"
                ).format(role=sql.Identifier(role_name), pw=sql.Literal(password))
            else:
                stmt = sql.SQL(
                    "ALTER ROLE {role} LOGIN PASSWORD {pw} "
                    "NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS INHERIT;"
                ).format(role=sql.Identifier(role_name), pw=sql.Literal(password))
            cur.execute(stmt)
            cur.execute(
                sql.SQL("GRANT {base} TO {role};").format(
                    base=sql.Identifier(base_role), role=sql.Identifier(role_name)
                )
            )
            cur.execute(
                sql.SQL("GRANT USAGE ON SCHEMA {sch} TO {role};").format(
                    sch=sql.Identifier(target_schema), role=sql.Identifier(role_name)
                )
            )


def provision_auth_login(
    admin_conn: Any, *, role_name: str, password: str, schema_name: str | None = None
) -> None:
    """Bootstrap-only helper creating a restricted LOGIN role inheriting `rag_auth`."""
    _provision_scoped_login(
        admin_conn, base_role="rag_auth", role_name=role_name, password=password, schema_name=schema_name
    )


def provision_admin_login(
    admin_conn: Any, *, role_name: str, password: str, schema_name: str | None = None
) -> None:
    """Bootstrap-only helper creating a restricted LOGIN role inheriting `rag_admin`."""
    _provision_scoped_login(
        admin_conn, base_role="rag_admin", role_name=role_name, password=password, schema_name=schema_name
    )


def verify_restricted_auth_connection(conn: Any) -> dict[str, Any]:
    """Fail closed if an auth DB connection is over-privileged or can read protected docs."""
    props = verify_restricted_runtime_connection(conn)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT has_table_privilege(current_user, 'documents', 'SELECT'), "
            "has_table_privilege(current_user, 'chunks', 'SELECT');"
        )
        can_docs, can_chunks = cur.fetchone()
        if can_docs or can_chunks:
            raise AuthorizationError(
                f"Auth role '{props['current_user']}' must NOT have SELECT on documents/chunks."
            )
    props["can_read_documents"] = False
    return props


@contextlib.contextmanager
def rls_transaction(conn: Any, ctx: SecurityContext) -> Iterator[Any]:
    """Open a transaction with transaction-local PostgreSQL RLS context (`SET LOCAL`).

    Automatically clears on commit, rollback, or exception so pooled/reused connections
    can never leak one user's security context into another user's transaction.
    """
    if not ctx.is_active:
        raise AuthorizationError("Cannot open RLS transaction for inactive SecurityContext.")
    groups_csv = ",".join(sorted(ctx.group_ids))
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("SELECT set_config('app.tenant_id', %s, TRUE);", (ctx.tenant_id,))
            cur.execute("SELECT set_config('app.user_id', %s, TRUE);", (ctx.user_id,))
            cur.execute("SELECT set_config('app.group_ids', %s, TRUE);", (groups_csv,))
            cur.execute("SELECT set_config('app.roles', %s, TRUE);", (",".join(sorted(ctx.roles)),))
            yield cur


def acl_cache_fingerprint(
    ctx: SecurityContext,
    authorized_resources: frozenset[AuthorizedResource] | frozenset[str],
) -> str:
    """Compute a stable SHA-256 fingerprint of a user's authorized `(doc_id, version)` set."""
    items = sorted(
        f"{r[0]}:v{r[1]}" if isinstance(r, tuple) else str(r)
        for r in authorized_resources
    )
    payload = json.dumps(
        [ctx.tenant_id, ctx.user_id, items],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class SecurityRepository:
    """Manages tenants, users, memberships, roles, groups, document ACLs, and audit logs."""

    def __init__(self, connection: Any, *, audit_logger: AuditLogger | None = None) -> None:
        self._conn = connection
        self.audit = audit_logger or AuditLogger(connection)

    # --- Bootstrap / Admin Setup (called with migration/owner role) ---

    def create_tenant(self, tenant_id: str, display_name: str) -> None:
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO tenants (tenant_id, display_name, is_active)
                    VALUES (%s, %s, TRUE)
                    ON CONFLICT (tenant_id) DO NOTHING;
                    """,
                    (tenant_id.strip(), display_name.strip()),
                )

    def create_local_user(
        self,
        user_id: str,
        email: str,
        plain_password: str,
        *,
        is_active: bool = True,
    ) -> None:
        pw_hash = hash_password(plain_password)
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO users (user_id, email, password_hash, is_active)
                    VALUES (%s, %s, %s, %s);
                    """,
                    (user_id.strip(), email.strip().lower(), pw_hash, is_active),
                )

    def authenticate_local_password(self, email: str, plain_password: str) -> str:
        """Verify email + bcrypt password hash and return stable `user_id`."""
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT user_id, password_hash, is_active FROM users WHERE email = %s;",
                (email.strip().lower(),),
            )
            row = cur.fetchone()
        if row is None or not row[1] or not row[2] or not verify_password(plain_password, row[1]):
            self.audit.record(
                event_type="auth.login",
                outcome="denied",
                reason_code="invalid_credentials_or_disabled",
                details={"email_hash": hashlib.sha256(email.strip().lower().encode()).hexdigest()[:12]},
            )
            raise AuthenticationError("Invalid credentials or disabled user.")
        self.audit.record(
            event_type="auth.login",
            outcome="success",
            reason_code="local_password_verified",
            actor_user_id=row[0],
        )
        return str(row[0])

    def link_external_identity(
        self,
        *,
        provider: str,
        external_subject: str,
        user_id: str,
        external_tenant_id: str | None = None,
    ) -> None:
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO external_identities (provider, external_subject, external_tenant_id, user_id)
                    VALUES (%s, %s, %s, %s);
                    """,
                    (provider, external_subject, external_tenant_id or "", user_id),
                )

    def add_membership(self, tenant_id: str, user_id: str, role_name: str) -> None:
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO tenant_memberships (tenant_id, user_id, is_active)
                    VALUES (%s, %s, TRUE)
                    ON CONFLICT (tenant_id, user_id) DO UPDATE SET is_active = TRUE;
                    """,
                    (tenant_id, user_id),
                )
                cur.execute(
                    """
                    INSERT INTO membership_roles (tenant_id, user_id, role_name)
                    VALUES (%s, %s, %s)
                    ON CONFLICT DO NOTHING;
                    """,
                    (tenant_id, user_id, role_name),
                )

    def add_group(self, tenant_id: str, group_id: str, display_name: str) -> None:
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO groups (tenant_id, group_id, display_name)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (tenant_id, group_id) DO NOTHING;
                    """,
                    (tenant_id, group_id, display_name),
                )

    def add_user_to_group(self, tenant_id: str, group_id: str, user_id: str) -> None:
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO group_memberships (tenant_id, group_id, user_id)
                    VALUES (%s, %s, %s)
                    ON CONFLICT DO NOTHING;
                    """,
                    (tenant_id, group_id, user_id),
                )

    def _validate_acl_principal_in_tenant(
        self,
        cur: Any,
        *,
        tenant_id: str,
        principal_type: str,
        principal_id: str,
    ) -> None:
        """Prevent cross-tenant principal references in `document_acls`."""
        if principal_type == "tenant_wide":
            return
        if principal_type == "user":
            cur.execute(
                "SELECT 1 FROM tenant_memberships WHERE tenant_id = %s AND user_id = %s;",
                (tenant_id, principal_id),
            )
            if cur.fetchone() is None:
                raise AuthorizationError(
                    "ACL user principal does not belong to target tenant."
                )
        elif principal_type == "group":
            cur.execute(
                "SELECT 1 FROM groups WHERE tenant_id = %s AND group_id = %s;",
                (tenant_id, principal_id),
            )
            if cur.fetchone() is None:
                raise AuthorizationError(
                    "ACL group principal does not belong to target tenant."
                )

    def set_document_acl(
        self,
        *,
        tenant_id: str,
        document_id: str,
        document_version: int,
        principal_type: str,  # "user" | "group" | "tenant_wide"
        principal_id: str = "*",
        effect: str = "allow",  # "allow" | "deny"
        permission: str = "read",
        actor: SecurityContext | None = None,
    ) -> None:
        """Grant or deny access to a specific document version (tenant-consistent).

        NOTE: For ordinary application calls, use `set_document_acl_authorized(actor, ...)`,
        which strictly requires a verified actor and prevents `document_manager` self-grants.
        """
        if actor is not None:
            actor.require_tenant_match(tenant_id)
            actor.require_permission(Permission.DOCUMENT_ACL_MANAGE, action="document:acl:manage")
        if principal_type not in ("user", "group", "tenant_wide"):
            raise ValueError(f"Invalid principal_type: {principal_type}")
        if effect not in ("allow", "deny"):
            raise ValueError(f"Invalid ACL effect: {effect}")
        pid = "*" if principal_type == "tenant_wide" else principal_id.strip()
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                self._validate_acl_principal_in_tenant(
                    cur,
                    tenant_id=tenant_id,
                    principal_type=principal_type,
                    principal_id=pid,
                )
                cur.execute(
                    """
                    INSERT INTO document_acls (
                        tenant_id, document_id, document_version,
                        principal_type, principal_id, permission, effect
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, document_id, document_version, principal_type, principal_id, permission)
                    DO UPDATE SET effect = EXCLUDED.effect;
                    """,
                    (tenant_id, document_id, document_version, principal_type, pid, permission, effect),
                )
        if actor is not None:
            self.audit.record(
                event_type="acl.updated",
                outcome="success",
                reason_code=f"{effect}_{principal_type}",
                actor_user_id=actor.user_id,
                tenant_id=tenant_id,
                target_resource_type="document",
                target_resource_id=f"{document_id}:v{document_version}",
                correlation_id=actor.correlation_id,
            )

    def set_document_acl_authorized(
        self,
        actor: SecurityContext | None,
        *,
        tenant_id: str,
        document_id: str,
        document_version: int,
        principal_type: str,
        principal_id: str = "*",
        effect: str = "allow",
        permission: str = "read",
    ) -> None:
        """Strictly authorized ACL update requiring a verified `SecurityContext` actor."""
        if actor is None:
            self.audit.record(
                event_type="acl.update_denied",
                outcome="denied",
                reason_code="missing_actor",
                tenant_id=tenant_id,
                target_resource_type="document",
                target_resource_id=f"{document_id}:v{document_version}",
            )
            raise AuthorizationError("Verified actor SecurityContext is required to modify ACLs.")
        fresh = self.refresh_security_context(actor)
        try:
            fresh.require_tenant_match(tenant_id)
            fresh.require_permission(Permission.DOCUMENT_ACL_MANAGE, action="document:acl:manage")
        except AuthorizationError:
            self.audit.record(
                event_type="acl.update_denied",
                outcome="denied",
                reason_code="insufficient_permission",
                actor_user_id=fresh.user_id,
                tenant_id=tenant_id,
                target_resource_type="document",
                target_resource_id=f"{document_id}:v{document_version}",
                correlation_id=fresh.correlation_id,
            )
            raise
        # Prevent non-admin document_manager from self-granting access to a restricted doc!
        if (
            "tenant_admin" not in fresh.roles
            and effect == "allow"
            and principal_type == "user"
            and principal_id.strip() == fresh.user_id
        ):
            allowed_versions = self.resolve_authorized_document_versions(fresh)
            if (document_id, document_version) not in allowed_versions:
                self.audit.record(
                    event_type="acl.update_denied",
                    outcome="denied",
                    reason_code="self_grant_restricted_document",
                    actor_user_id=fresh.user_id,
                    tenant_id=tenant_id,
                    target_resource_type="document",
                    target_resource_id=f"{document_id}:v{document_version}",
                    correlation_id=fresh.correlation_id,
                )
                raise AuthorizationError(
                    "Document managers cannot self-grant access to restricted documents they cannot already read."
                )
        self.set_document_acl(
            tenant_id=tenant_id,
            document_id=document_id,
            document_version=document_version,
            principal_type=principal_type,
            principal_id=principal_id,
            effect=effect,
            permission=permission,
            actor=fresh,
        )

    def revoke_document_acl(
        self,
        *,
        tenant_id: str,
        document_id: str,
        document_version: int,
        principal_type: str,
        principal_id: str,
        permission: str = "read",
        actor: SecurityContext | None = None,
    ) -> int:
        if actor is not None:
            actor.require_tenant_match(tenant_id)
            actor.require_permission(Permission.DOCUMENT_ACL_MANAGE, action="document:acl:manage")
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM document_acls
                    WHERE tenant_id = %s
                      AND document_id = %s
                      AND document_version = %s
                      AND principal_type = %s
                      AND principal_id = %s
                      AND permission = %s;
                    """,
                    (tenant_id, document_id, document_version, principal_type, principal_id, permission),
                )
                deleted = int(cur.rowcount or 0)
        if actor is not None:
            self.audit.record(
                event_type="acl.revoked",
                outcome="success",
                reason_code="revoked" if deleted else "not_found",
                actor_user_id=actor.user_id,
                tenant_id=tenant_id,
                target_resource_type="document",
                target_resource_id=f"{document_id}:v{document_version}",
                correlation_id=actor.correlation_id,
            )
        return deleted

    def assign_role(
        self,
        actor: SecurityContext,
        *,
        target_user_id: str,
        target_tenant_id: str,
        role_name: str,
    ) -> None:
        """Assign a tenant-scoped role enforcing no self-escalation or cross-tenant grants."""
        fresh = self.refresh_security_context(actor)
        try:
            require_can_assign_role(
                fresh,
                target_user_id=target_user_id,
                target_tenant_id=target_tenant_id,
                role_to_assign=role_name,
            )
        except AuthorizationError:
            self.audit.record(
                event_type="role.assign_denied",
                outcome="denied",
                reason_code="policy_violation",
                actor_user_id=fresh.user_id,
                tenant_id=target_tenant_id,
                target_resource_type="user",
                target_resource_id=target_user_id,
                correlation_id=fresh.correlation_id,
            )
            raise
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO membership_roles (tenant_id, user_id, role_name)
                    VALUES (%s, %s, %s)
                    ON CONFLICT DO NOTHING;
                    """,
                    (target_tenant_id, target_user_id, role_name),
                )
        self.audit.record(
            event_type="role.assigned",
            outcome="success",
            reason_code=role_name,
            actor_user_id=fresh.user_id,
            tenant_id=target_tenant_id,
            target_resource_type="user",
            target_resource_id=target_user_id,
            correlation_id=fresh.correlation_id,
        )

    # --- Resolution & Authorization ---

    def resolve_security_context(
        self,
        *,
        provider: str,
        subject: str,
        tenant_id: str,
        external_tenant_id: str | None = None,
        correlation_id: str | None = None,
    ) -> SecurityContext:
        """Map verified identity `(provider, external_tenant_id, subject)` + `tenant_id` to active SecurityContext."""
        with self._conn.cursor() as cur:
            if provider == "local_jwt":
                cur.execute(
                    "SELECT user_id, is_active FROM users WHERE user_id = %s;",
                    (subject,),
                )
            else:
                cur.execute(
                    """
                    SELECT u.user_id, u.is_active
                    FROM external_identities e
                    JOIN users u ON u.user_id = e.user_id
                    WHERE e.provider = %s
                      AND e.external_subject = %s
                      AND COALESCE(e.external_tenant_id, '') = COALESCE(%s, '');
                    """,
                    (provider, subject, external_tenant_id),
                )
            u_row = cur.fetchone()
            if u_row is None or not u_row[1]:
                raise AuthenticationError("Unknown or disabled user identity.")
            user_id = str(u_row[0])

            cur.execute(
                """
                SELECT m.is_active, t.is_active
                FROM tenant_memberships m
                JOIN tenants t ON t.tenant_id = m.tenant_id
                WHERE m.tenant_id = %s AND m.user_id = %s;
                """,
                (tenant_id, user_id),
            )
            m_row = cur.fetchone()
            if m_row is None or not m_row[0] or not m_row[1]:
                self.audit.record(
                    event_type="authz.membership_denied",
                    outcome="denied",
                    reason_code="no_active_membership",
                    actor_user_id=user_id,
                    tenant_id=tenant_id,
                )
                raise AuthorizationError("No active membership in requested tenant.")

            cur.execute(
                """
                SELECT role_name FROM membership_roles
                WHERE tenant_id = %s AND user_id = %s;
                """,
                (tenant_id, user_id),
            )
            roles = frozenset(str(r[0]) for r in cur.fetchall())

            cur.execute(
                """
                SELECT group_id FROM group_memberships
                WHERE tenant_id = %s AND user_id = %s;
                """,
                (tenant_id, user_id),
            )
            groups = frozenset(str(r[0]) for r in cur.fetchall())

        return SecurityContext(
            user_id=user_id,
            tenant_id=tenant_id,
            roles=roles,
            permissions=resolve_permissions(roles),
            auth_provider=provider,
            group_ids=groups,
            is_active=True,
            correlation_id=correlation_id or "",
        )

    def refresh_security_context(self, ctx: SecurityContext) -> SecurityContext:
        """Re-resolve active user, tenant, membership, roles, and groups from PostgreSQL."""
        if not ctx.is_active:
            raise AuthorizationError("SecurityContext is inactive.")
        with self._conn.cursor() as cur:
            cur.execute("SELECT is_active FROM users WHERE user_id = %s;", (ctx.user_id,))
            u_row = cur.fetchone()
            if u_row is None or not u_row[0]:
                raise AuthenticationError("User identity is disabled or no longer exists.")

            cur.execute(
                """
                SELECT m.is_active, t.is_active
                FROM tenant_memberships m
                JOIN tenants t ON t.tenant_id = m.tenant_id
                WHERE m.tenant_id = %s AND m.user_id = %s;
                """,
                (ctx.tenant_id, ctx.user_id),
            )
            m_row = cur.fetchone()
            if m_row is None or not m_row[0] or not m_row[1]:
                raise AuthorizationError("Tenant membership is inactive or revoked.")

            cur.execute(
                "SELECT role_name FROM membership_roles WHERE tenant_id = %s AND user_id = %s;",
                (ctx.tenant_id, ctx.user_id),
            )
            roles = frozenset(str(r[0]) for r in cur.fetchall())
            cur.execute(
                "SELECT group_id FROM group_memberships WHERE tenant_id = %s AND user_id = %s;",
                (ctx.tenant_id, ctx.user_id),
            )
            groups = frozenset(str(r[0]) for r in cur.fetchall())

        return SecurityContext(
            user_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            roles=roles,
            permissions=resolve_permissions(roles),
            auth_provider=ctx.auth_provider,
            group_ids=groups,
            is_active=True,
            correlation_id=ctx.correlation_id,
        )

    def resolve_authorized_document_versions(
        self, ctx: SecurityContext
    ) -> frozenset[AuthorizedResource]:
        """Return exact `(document_id, document_version)` pairs authorized for `ctx`."""
        fresh = self.refresh_security_context(ctx)
        fresh.require_permission(Permission.DOCUMENT_READ, action="document:read")
        groups = list(fresh.group_ids)
        with rls_transaction(self._conn, fresh) as cur:
            cur.execute(
                """
                SELECT DISTINCT a.document_id::text, a.document_version
                FROM document_acls a
                WHERE a.tenant_id = %s
                  AND a.permission = 'read'
                  AND a.effect = 'allow'
                  AND (
                      a.principal_type = 'tenant_wide'
                      OR (a.principal_type = 'user' AND a.principal_id = %s)
                      OR (a.principal_type = 'group' AND a.principal_id = ANY(%s))
                  )
                  AND NOT EXISTS (
                      SELECT 1
                      FROM document_acls d
                      WHERE d.tenant_id = a.tenant_id
                        AND d.document_id = a.document_id
                        AND d.document_version = a.document_version
                        AND d.permission = 'read'
                        AND d.effect = 'deny'
                        AND (
                            (d.principal_type = 'user' AND d.principal_id = %s)
                            OR (d.principal_type = 'group' AND d.principal_id = ANY(%s))
                        )
                  );
                """,
                (fresh.tenant_id, fresh.user_id, groups, fresh.user_id, groups),
            )
            return frozenset((str(r[0]), int(r[1])) for r in cur.fetchall())

    def resolve_authorized_document_ids(self, ctx: SecurityContext) -> frozenset[str]:
        """Return document IDs with at least one authorized version (prefer versioned API)."""
        return frozenset(doc_id for doc_id, _ver in self.resolve_authorized_document_versions(ctx))

    def require_document_read(
        self, ctx: SecurityContext, document_id: str, document_version: int | None = None
    ) -> None:
        """Raise ResourceAccessDeniedError if `ctx` cannot read `document_id` (or version)."""
        authorized = self.resolve_authorized_document_versions(ctx)
        if document_version is not None:
            allowed = (document_id, int(document_version)) in authorized
        else:
            allowed = any(d_id == document_id for d_id, _v in authorized)
        if not allowed:
            self.audit.record(
                event_type="authz.document_denied",
                outcome="denied",
                reason_code="acl_denied",
                actor_user_id=ctx.user_id,
                tenant_id=ctx.tenant_id,
                target_resource_type="document",
                target_resource_id=f"{document_id}:v{document_version}" if document_version is not None else document_id,
                correlation_id=ctx.correlation_id,
            )
            raise ResourceAccessDeniedError("Access to requested document is denied.")

    def read_audit_events(self, actor: SecurityContext, *, limit: int = 100) -> list[dict[str, Any]]:
        """Read tenant-scoped security audit events (strictly requires `audit:read`)."""
        fresh = self.refresh_security_context(actor)
        try:
            fresh.require_permission(Permission.AUDIT_READ, action="audit:read")
        except AuthorizationError:
            self.audit.record(
                event_type="audit.read_denied",
                outcome="denied",
                reason_code="missing_audit_read",
                actor_user_id=fresh.user_id,
                tenant_id=fresh.tenant_id,
                correlation_id=fresh.correlation_id,
            )
            raise
        bounded = max(1, min(int(limit), 500))
        with rls_transaction(self._conn, fresh) as cur:
            cur.execute(
                """
                SELECT event_id::text, event_type, outcome, reason_code, actor_user_id,
                       tenant_id, target_resource_type, target_resource_id,
                       correlation_id, details_json, created_at
                FROM security_audit_events
                WHERE tenant_id = %s
                ORDER BY created_at DESC
                LIMIT %s;
                """,
                (fresh.tenant_id, bounded),
            )
            rows = cur.fetchall()
        return [
            {
                "event_id": r[0],
                "event_type": r[1],
                "outcome": r[2],
                "reason_code": r[3],
                "actor_user_id": r[4],
                "tenant_id": r[5],
                "target_resource_type": r[6],
                "target_resource_id": r[7],
                "correlation_id": r[8],
                "details": r[9] if isinstance(r[9], dict) else {},
                "created_at": str(r[10]),
            }
            for r in rows
        ]

