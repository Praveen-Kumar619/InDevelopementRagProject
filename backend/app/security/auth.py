"""Modular authentication providers: Local dev JWT (HS256) and Microsoft Entra ID (RS256)."""

from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jwt
from jwt.algorithms import RSAAlgorithm

from app.security.exceptions import AuthenticationError


@dataclass(frozen=True)
class VerifiedTokenClaims:
    """Verified identity claims extracted ONLY after cryptographic JWT validation."""

    provider: str  # "local_jwt" | "entra_id"
    subject: str  # Stable provider subject (never rely solely on mutable email)
    issuer: str
    audience: str
    external_tenant_id: str | None = None
    email: str | None = None
    raw_claims: dict[str, Any] | None = None


class LocalJWTAuthProvider:
    """Mode A: Local development JWT provider using HS256 and strict claim validation.

    Requires explicit `enabled=True` so local dev auth cannot accidentally become a
    production fallback. No hardcoded signing secrets or default admin accounts.
    """

    def __init__(
        self,
        *,
        signing_secret: str,
        issuer: str = "rag-platform-local",
        audience: str = "rag-platform-api",
        token_ttl_seconds: int = 3600,
        enabled: bool = False,
    ) -> None:
        if not enabled:
            raise AuthenticationError(
                "Local development authentication is disabled. Explicitly opt in for local dev/testing."
            )
        if not isinstance(signing_secret, str) or len(signing_secret) < 32:
            raise ValueError("JWT signing_secret must be at least 32 characters.")
        if token_ttl_seconds < 60:
            raise ValueError("token_ttl_seconds must be >= 60.")
        self._secret = signing_secret
        self.issuer = issuer
        self.audience = audience
        self.token_ttl_seconds = token_ttl_seconds

    def issue_token(
        self,
        *,
        user_id: str,
        email: str | None = None,
        extra_claims: dict[str, Any] | None = None,
        ttl_seconds: int | None = None,
    ) -> str:
        """Issue a signed HS256 JWT access token with required claims."""
        if not user_id or not user_id.strip():
            raise ValueError("user_id must be non-empty.")
        now = int(time.time())
        exp = now + int(ttl_seconds if ttl_seconds is not None else self.token_ttl_seconds)
        payload: dict[str, Any] = {
            "sub": user_id.strip(),
            "iss": self.issuer,
            "aud": self.audience,
            "iat": now,
            "nbf": now,
            "exp": exp,
            "typ": "access",
        }
        if email:
            payload["email"] = email
        if extra_claims:
            for k, v in extra_claims.items():
                if k not in ("sub", "iss", "aud", "iat", "nbf", "exp", "typ"):
                    payload[k] = v
        return jwt.encode(payload, self._secret, algorithm="HS256")

    def verify_token(self, token: str | None) -> VerifiedTokenClaims:
        """Cryptographically verify a local access JWT and fail closed on any error."""
        if not isinstance(token, str) or not token.strip():
            raise AuthenticationError("Missing Bearer access token.")
        try:
            claims = jwt.decode(
                token.strip(),
                self._secret,
                algorithms=["HS256"],
                issuer=self.issuer,
                audience=self.audience,
                options={"require": ["sub", "iss", "aud", "exp", "iat"]},
            )
        except jwt.ExpiredSignatureError as err:
            raise AuthenticationError("Access token has expired.") from err
        except jwt.InvalidTokenError as err:
            raise AuthenticationError(f"Invalid access token: {err}") from err

        if claims.get("typ") != "access":
            raise AuthenticationError("Token is not an API access token.")
        sub = str(claims.get("sub") or "").strip()
        if not sub:
            raise AuthenticationError("Access token missing valid subject claim.")
        return VerifiedTokenClaims(
            provider="local_jwt",
            subject=sub,
            issuer=str(claims["iss"]),
            audience=str(claims["aud"]),
            email=str(claims["email"]) if claims.get("email") else None,
            raw_claims=dict(claims),
        )


class EntraIDAuthProvider:
    """Mode B: Microsoft Entra ID-compatible RS256 access-token validator.

    Validates signature via cached JWKS, issuer, audience, trusted directory `tid`,
    expiry/nbf, and stable `oid`/`sub`. Rejects ID tokens lacking API access claims.
    NOTE: Locally tested with mocked JWKS/RSA keys; live Azure Entra verification
    requires an Entra app registration and tenant.
    """

    def __init__(
        self,
        *,
        client_id: str,
        trusted_tenant_ids: frozenset[str] | set[str],
        api_audience: str,
        jwks_fetcher: Callable[[str], dict[str, Any]] | None = None,
        jwks_cache_ttl_seconds: int = 3600,
        expected_scopes: frozenset[str] | set[str] | None = None,
        expected_roles: frozenset[str] | set[str] | None = None,
    ) -> None:
        if not client_id or not client_id.strip():
            raise ValueError("Entra client_id must be non-empty.")
        if not trusted_tenant_ids:
            raise ValueError("At least one trusted Entra directory tenant ID is required.")
        if not api_audience or not api_audience.strip():
            raise ValueError("Entra api_audience must be non-empty.")
        self.client_id = client_id.strip()
        self.trusted_tenant_ids = frozenset(t.strip() for t in trusted_tenant_ids if t.strip())
        self.api_audience = api_audience.strip()
        self._jwks_fetcher = jwks_fetcher or self._default_fetch_jwks
        self._jwks_cache_ttl = jwks_cache_ttl_seconds
        self.expected_scopes = frozenset(expected_scopes) if expected_scopes else frozenset()
        self.expected_roles = frozenset(expected_roles) if expected_roles else frozenset()
        self._jwks_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    @staticmethod
    def _default_fetch_jwks(jwks_uri: str) -> dict[str, Any]:
        with urllib.request.urlopen(jwks_uri, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _fetch_jwks(self, tid: str) -> dict[str, Any]:
        jwks_uri = f"https://login.microsoftonline.com/{tid}/discovery/v2.0/keys"
        try:
            jwks = self._jwks_fetcher(jwks_uri)
        except Exception as err:
            raise AuthenticationError(f"Failed to retrieve Entra JWKS: {err}") from err
        self._jwks_cache[tid] = (time.monotonic(), jwks)
        return jwks

    def _get_signing_key(self, tid: str, kid: str) -> Any:
        now = time.monotonic()
        cached = self._jwks_cache.get(tid)
        if cached is not None and (now - cached[0]) < self._jwks_cache_ttl:
            jwks = cached[1]
            used_cache = True
        else:
            jwks = self._fetch_jwks(tid)
            used_cache = False

        for key_dict in jwks.get("keys", []):
            if key_dict.get("kid") == kid:
                return RSAAlgorithm.from_jwk(json.dumps(key_dict))

        # Key rotation support: if `kid` missed in cache, force one refresh.
        if used_cache:
            jwks = self._fetch_jwks(tid)
            for key_dict in jwks.get("keys", []):
                if key_dict.get("kid") == kid:
                    return RSAAlgorithm.from_jwk(json.dumps(key_dict))
        raise AuthenticationError("Unknown Entra token signing key (kid).")

    def verify_token(self, token: str | None) -> VerifiedTokenClaims:
        """Validate an Entra ID RS256 API access token and fail closed on any error."""
        if not isinstance(token, str) or not token.strip():
            raise AuthenticationError("Missing Entra Bearer access token.")
        raw = token.strip()
        try:
            header = jwt.get_unverified_header(raw)
            if header.get("alg") != "RS256":
                raise AuthenticationError(f"Disallowed JWT algorithm '{header.get('alg')}'.")
            kid = header.get("kid")
            if not kid or not isinstance(kid, str):
                raise AuthenticationError("Missing JWT signing key id (kid).")
            # Peek only `tid` to locate the trusted tenant JWKS; full payload verified below!
            unverified = jwt.decode(raw, options={"verify_signature": False})
            tid = str(unverified.get("tid") or "").strip()
            if not tid or tid not in self.trusted_tenant_ids:
                raise AuthenticationError("Untrusted Entra directory tenant ID.")
            pub_key = self._get_signing_key(tid, kid)
            expected_issuer = f"https://login.microsoftonline.com/{tid}/v2.0"
            claims = jwt.decode(
                raw,
                pub_key,
                algorithms=["RS256"],
                issuer=expected_issuer,
                audience=self.api_audience,
                options={"require": ["sub", "iss", "aud", "exp", "iat", "tid"]},
            )
        except AuthenticationError:
            raise
        except jwt.ExpiredSignatureError as err:
            raise AuthenticationError("Entra access token has expired.") from err
        except jwt.InvalidTokenError as err:
            raise AuthenticationError(f"Invalid Entra access token: {err}") from err

        # Distinguish API access tokens (scp/roles present) from raw ID tokens.
        token_scp = set(str(claims.get("scp") or "").split()) if claims.get("scp") else set()
        raw_roles = claims.get("roles")
        token_roles = set(str(r) for r in raw_roles) if isinstance(raw_roles, list) else set()
        if claims.get("aud") == self.client_id and not (token_scp or token_roles):
            raise AuthenticationError("ID tokens cannot be used as API access tokens.")
        if self.expected_scopes and not (self.expected_scopes & token_scp):
            raise AuthenticationError("Entra access token missing required delegated scope.")
        if self.expected_roles and not (self.expected_roles & token_roles):
            raise AuthenticationError("Entra access token missing required application role.")
        stable_sub = str(claims.get("oid") or claims.get("sub") or "").strip()
        if not stable_sub:
            raise AuthenticationError("Entra access token missing stable oid/sub identity.")
        return VerifiedTokenClaims(
            provider="entra_id",
            subject=stable_sub,
            issuer=str(claims["iss"]),
            audience=str(claims["aud"]),
            external_tenant_id=tid,
            email=str(claims.get("preferred_username") or claims.get("email") or "") or None,
            raw_claims=dict(claims),
        )

