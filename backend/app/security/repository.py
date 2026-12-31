"""PostgreSQL security repository, RLS transaction context, RBAC & document ACL resolver."""

from __future__ import annotations

import contextlib
import hashlib
import json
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


def acl_cache_fingerprint(ctx: SecurityContext, authorized_doc_ids: frozenset[str]) -> str:
    """Compute a stable SHA-256 fingerprint of a user's current authorized document set."""
    payload = json.dumps(
        [ctx.tenant_id, ctx.user_id, sorted(authorized_doc_ids)],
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
                    (provider, external_subject, external_tenant_id, user_id),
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
        """Grant or deny access to a specific document version (tenant-consistent)."""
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
                return int(cur.rowcount or 0)

    def assign_role(
        self,
        actor: SecurityContext,
        *,
        target_user_id: str,
        target_tenant_id: str,
        role_name: str,
    ) -> None:
        """Assign a tenant-scoped role enforcing no self-escalation or cross-tenant grants."""
        require_can_assign_role(
            actor,
            target_user_id=target_user_id,
            target_tenant_id=target_tenant_id,
            role_to_assign=role_name,
        )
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
            actor_user_id=actor.user_id,
            tenant_id=target_tenant_id,
            target_resource_type="user",
            target_resource_id=target_user_id,
            correlation_id=actor.correlation_id,
        )

    # --- Resolution & Authorization ---

    def resolve_security_context(
        self,
        *,
        provider: str,
        subject: str,
        tenant_id: str,
        correlation_id: str | None = None,
    ) -> SecurityContext:
        """Map verified identity `(provider, subject)` + `tenant_id` to active SecurityContext."""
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
                    WHERE e.provider = %s AND e.external_subject = %s;
                    """,
                    (provider, subject),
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

    def resolve_authorized_document_ids(self, ctx: SecurityContext) -> frozenset[str]:
        """Return document IDs within `ctx.tenant_id` explicitly allowing read access.

        Precedence: explicit `deny` for user/group overrides any `allow` (user/group/tenant_wide).
        Default policy: RESTRICTED (no ACL row => no access).
        """
        ctx.require_permission(Permission.DOCUMENT_READ, action="document:read")
        groups = list(ctx.group_ids)
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT a.document_id::text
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
                (ctx.tenant_id, ctx.user_id, groups, ctx.user_id, groups),
            )
            return frozenset(str(r[0]) for r in cur.fetchall())

    def require_document_read(self, ctx: SecurityContext, document_id: str) -> None:
        """Raise ResourceAccessDeniedError if `ctx` cannot read `document_id`."""
        authorized = self.resolve_authorized_document_ids(ctx)
        if document_id not in authorized:
            self.audit.record(
                event_type="authz.document_denied",
                outcome="denied",
                reason_code="acl_denied",
                actor_user_id=ctx.user_id,
                tenant_id=ctx.tenant_id,
                target_resource_type="document",
                target_resource_id=document_id,
                correlation_id=ctx.correlation_id,
            )
            raise ResourceAccessDeniedError("Access to requested document is denied.")

