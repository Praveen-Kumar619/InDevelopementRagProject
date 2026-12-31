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
    AuthorizedResource,
    SecurityRepository,
    acl_cache_fingerprint,
    get_app_database_url,
    provision_runtime_login,
    rls_transaction,
    verify_restricted_runtime_connection,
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
    "AuthorizedResource",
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
    "get_app_database_url",
    "hash_password",
    "provision_runtime_login",
    "require_can_assign_role",
    "resolve_permissions",
    "rls_transaction",
    "verify_password",
    "verify_restricted_runtime_connection",
]

