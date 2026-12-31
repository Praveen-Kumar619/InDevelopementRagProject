"""Typed security exceptions with clean HTTP status mapping for Phase 7 FastAPI."""

from __future__ import annotations


class SecurityError(Exception):
    """Base exception for authentication, authorization, and secret errors."""

    http_status: int = 500


class AuthenticationError(SecurityError):
    """Raised when credentials are missing, invalid, expired, or unmapped (HTTP 401)."""

    http_status: int = 401


class AuthorizationError(SecurityError):
    """Raised when an authenticated principal lacks required permission/scope (HTTP 403)."""

    http_status: int = 403


class ResourceAccessDeniedError(AuthorizationError):
    """Raised when access to a specific document, citation, or thread is denied.

    Avoids leaking whether an unauthorized resource ID exists.
    """

    http_status: int = 403


class SecretNotFoundError(SecurityError):
    """Raised when a required secret cannot be resolved from the configured provider."""

    http_status: int = 500

