"""Trusted immutable SecurityContext, granular RBAC permissions, and default-deny checks."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum

from app.security.exceptions import AuthorizationError


class Permission(str, Enum):
    """Granular tenant-scoped permissions (never scatter raw role-name checks)."""

    QUERY_EXECUTE = "query:execute"
    DOCUMENT_READ = "document:read"
    DOCUMENT_INGEST = "document:ingest"
    DOCUMENT_UPDATE = "document:update"
    DOCUMENT_DELETE = "document:delete"
    DOCUMENT_ACL_MANAGE = "document:acl:manage"
    TENANT_MEMBERSHIP_MANAGE = "tenant:membership:manage"
    TENANT_ROLE_ASSIGN = "tenant:role:assign"
    AUDIT_READ = "audit:read"


# Notice: tenant_admin does NOT automatically receive raw document content access
# without an explicit document ACL grant (separation of duties), while still
# managing tenant memberships, roles, ACLs, and audit logs.
ROLE_PERMISSIONS: dict[str, frozenset[Permission]] = {
    "tenant_admin": frozenset(
        {
            Permission.DOCUMENT_ACL_MANAGE,
            Permission.DOCUMENT_INGEST,
            Permission.DOCUMENT_UPDATE,
            Permission.DOCUMENT_DELETE,
            Permission.TENANT_MEMBERSHIP_MANAGE,
            Permission.TENANT_ROLE_ASSIGN,
            Permission.AUDIT_READ,
        }
    ),
    "document_manager": frozenset(
        {
            Permission.DOCUMENT_READ,
            Permission.DOCUMENT_INGEST,
            Permission.DOCUMENT_UPDATE,
            Permission.DOCUMENT_ACL_MANAGE,
            Permission.QUERY_EXECUTE,
        }
    ),
    "knowledge_reader": frozenset(
        {
            Permission.QUERY_EXECUTE,
            Permission.DOCUMENT_READ,
        }
    ),
    "auditor": frozenset(
        {
            Permission.AUDIT_READ,
        }
    ),
}

# Explicit privilege ranking for role-assignment checks (prevents self-escalation).
ROLE_RANK: dict[str, int] = {
    "knowledge_reader": 1,
    "auditor": 1,
    "document_manager": 2,
    "tenant_admin": 3,
}


def resolve_permissions(roles: frozenset[str] | set[str] | tuple[str, ...]) -> frozenset[Permission]:
    """Compute effective permissions from tenant-scoped roles (default deny)."""
    perms: set[Permission] = set()
    for role in roles:
        perms.update(ROLE_PERMISSIONS.get(role, frozenset()))
    return frozenset(perms)


@dataclass(frozen=True)
class SecurityContext:
    """Verified, immutable internal security context resolved from credentials + DB state.

    Never construct this directly from untrusted client-supplied tenant_id or roles.
    """

    user_id: str
    tenant_id: str
    roles: frozenset[str]
    permissions: frozenset[Permission]
    auth_provider: str  # "local_jwt" | "entra_id" | "service"
    group_ids: frozenset[str] = field(default_factory=frozenset)
    is_active: bool = True
    correlation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])

    def __post_init__(self) -> None:
        if not self.user_id or not self.user_id.strip():
            raise AuthorizationError("SecurityContext requires a non-empty user_id.")
        if not self.tenant_id or not self.tenant_id.strip():
            raise AuthorizationError("SecurityContext requires a non-empty tenant_id.")

    def has_permission(self, permission: Permission) -> bool:
        return self.is_active and (permission in self.permissions)

    def require_permission(self, permission: Permission, *, action: str = "") -> None:
        """Fail closed if user is inactive or lacks the required granular permission."""
        if not self.is_active:
            raise AuthorizationError("Inactive user or membership cannot perform operations.")
        if permission not in self.permissions:
            label = action or permission.value
            raise AuthorizationError(f"Permission denied for '{label}'.")

    def require_tenant_match(self, target_tenant_id: str) -> None:
        """Block any cross-tenant operation immediately."""
        if not self.is_active or not target_tenant_id or target_tenant_id.strip() != self.tenant_id:
            raise AuthorizationError("Cross-tenant access denied.")


def require_can_assign_role(
    actor: SecurityContext,
    *,
    target_user_id: str,
    target_tenant_id: str,
    role_to_assign: str,
) -> None:
    """Enforce tenant-scoped role assignment without self-escalation or cross-tenant grants."""
    actor.require_tenant_match(target_tenant_id)
    actor.require_permission(Permission.TENANT_ROLE_ASSIGN, action="tenant:role:assign")
    if role_to_assign not in ROLE_PERMISSIONS:
        raise AuthorizationError(f"Unknown role '{role_to_assign}'.")
    if actor.user_id == target_user_id:
        raise AuthorizationError("Self-escalation via self role assignment is prohibited.")
    actor_max_rank = max((ROLE_RANK.get(r, 0) for r in actor.roles), default=0)
    target_rank = ROLE_RANK.get(role_to_assign, 99)
    if target_rank > actor_max_rank:
        raise AuthorizationError("Cannot assign a role exceeding the actor's own privilege rank.")

