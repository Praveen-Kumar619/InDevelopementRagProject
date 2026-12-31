"""Phase 6 enterprise security package: auth, RBAC, document ACLs, RLS, secrets, audit."""

from app.security.audit import AuditEvent, AuditLogger
from app.security.auth import EntraIDAuthProvider, LocalJWTAuthProvider, VerifiedTokenClaims
from app.security.context import (
    ROLE_PERMISSIONS,
    Permission,
    SecurityContext,
    require_can_assign_role,
    resolve_permissions,
)
from app.security.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ResourceAccessDeniedError,
    SecretNotFoundError,
    SecurityError,
)
from app.security.passwords import hash_password, verify_password
from app.security.repository import (
    SecurityRepository,
    acl_cache_fingerprint,
    rls_transaction,
)
from app.security.secrets import (
    AzureKeyVaultSecretProvider,
    EnvSecretProvider,
    SecretProvider,
)

__all__ = [
    "AuditEvent",
    "AuditLogger",
    "AuthenticationError",
    "AuthorizationError",
    "AzureKeyVaultSecretProvider",
    "EntraIDAuthProvider",
    "EnvSecretProvider",
    "LocalJWTAuthProvider",
    "Permission",
    "ROLE_PERMISSIONS",
    "ResourceAccessDeniedError",
    "SecretNotFoundError",
    "SecretProvider",
    "SecurityContext",
    "SecurityError",
    "SecurityRepository",
    "VerifiedTokenClaims",
    "acl_cache_fingerprint",
    "hash_password",
    "require_can_assign_role",
    "resolve_permissions",
    "rls_transaction",
    "verify_password",
]

