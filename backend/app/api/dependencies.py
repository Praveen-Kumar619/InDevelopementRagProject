"""FastAPI dependency injection, restricted DB lifecycle, model reuse, and auth guards."""

from __future__ import annotations

import collections
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import Depends, Header, HTTPException, Request, status

from app.agentic.config import AgenticConfig
from app.core.config import AppSettings
from app.embeddings.embedder import LocalEmbedder
from app.generation.langchain_ollama import LocalOllamaChatModel
from app.generation.ollama_client import OllamaClient
from app.security.auth import LocalJWTAuthProvider
from app.security.context import Permission, SecurityContext, resolve_permissions
from app.security.exceptions import AuthenticationError, AuthorizationError
from app.security.repository import (
    SecurityRepository,
    verify_restricted_auth_connection,
    verify_restricted_runtime_connection,
)
from app.security.secure_rag import SecureAgenticRAGService, SecureHybridRetriever
from app.storage.pgvector_store import PgVectorStore, connect_pgvector


class LoginRateLimiter:
    """Process-local sliding-window rate limiter for local dev login protection.

    NOTE: Process-local only; distributed production deployments should enforce
    rate limiting at an API gateway or shared store.
    """

    def __init__(self, max_attempts: int = 10, window_seconds: int = 60) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._hits: dict[str, collections.deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            q = self._hits.setdefault(key, collections.deque())
            while q and (now - q[0]) > self.window_seconds:
                q.popleft()
            if len(q) >= self.max_attempts:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many login attempts. Please wait and try again.",
                )
            q.append(now)


class AppContainer:
    """Holds reusable models and config while opening request-scoped DB connections."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        embedder: LocalEmbedder | None = None,
        ollama_client: OllamaClient | Any | None = None,
        auth_provider: LocalJWTAuthProvider | None = None,
        verify_db_on_init: bool = True,
        conn_factory: Any | None = None,
        auth_conn_factory: Any | None = None,
        admin_conn_factory: Any | None = None,
    ) -> None:
        self.settings = settings
        self._embedder = embedder
        self._ollama_client = ollama_client
        self._conn_factory = conn_factory
        self._auth_conn_factory = auth_conn_factory
        self._admin_conn_factory = admin_conn_factory
        self._lock = threading.Lock()
        self.login_limiter = LoginRateLimiter(
            max_attempts=settings.max_login_attempts_per_window,
            window_seconds=settings.login_window_seconds,
        )
        # Bounded inference & ingestion concurrency guards for local CPU laptop.
        self.chat_semaphore = threading.Semaphore(2)
        self.ingest_semaphore = threading.Semaphore(1)
        self.verified_runtime_role: dict[str, Any] | None = None

        if auth_provider is not None:
            self.auth_provider: LocalJWTAuthProvider | None = auth_provider
        elif settings.local_dev_auth_enabled and len(settings.jwt_signing_secret) >= 32:
            self.auth_provider = LocalJWTAuthProvider(
                signing_secret=settings.jwt_signing_secret,
                issuer=settings.jwt_issuer,
                audience=settings.jwt_audience,
                token_ttl_seconds=settings.jwt_ttl_seconds,
                enabled=True,
            )
        else:
            self.auth_provider = None

        if verify_db_on_init:
            conn = self.open_runtime_connection()
            try:
                self.verified_runtime_role = verify_restricted_runtime_connection(conn)
            finally:
                conn.close()

    def open_runtime_connection(self) -> Any:
        """Open a restricted, verified runtime PostgreSQL connection."""
        if self._conn_factory is not None:
            return self._conn_factory()
        if not self.settings.app_database_url:
            raise AuthorizationError(
                "APP_DATABASE_URL is required; refusing to connect with a privileged fallback."
            )
        conn = connect_pgvector(self.settings.app_database_url)
        verify_restricted_runtime_connection(conn)
        return conn

    def open_auth_connection(self) -> Any:
        """Open a narrowly scoped `rag_auth` connection for credential verification."""
        if self._auth_conn_factory is not None:
            return self._auth_conn_factory()
        url = self.settings.auth_database_url
        if not url:
            raise AuthorizationError(
                "AUTH_DATABASE_URL is required; refusing to fall back to privileged DATABASE_URL."
            )
        conn = connect_pgvector(url)
        verify_restricted_auth_connection(conn)
        return conn

    def open_admin_connection(self) -> Any:
        """Open a narrowly scoped `rag_admin` connection for RBAC/group/ACL mutations."""
        if self._admin_conn_factory is not None:
            return self._admin_conn_factory()
        if not self.settings.admin_database_url:
            return self.open_runtime_connection()
        conn = connect_pgvector(self.settings.admin_database_url)
        verify_restricted_runtime_connection(conn)
        return conn

    def get_embedder(self) -> LocalEmbedder:
        if self._embedder is None:
            with self._lock:
                if self._embedder is None:
                    self._embedder = LocalEmbedder(
                        model_name=self.settings.embedding_model_name,
                        offline_mode=self.settings.offline_models,
                    )
        return self._embedder

    def get_ollama_client(self) -> OllamaClient | Any:
        if self._ollama_client is None:
            with self._lock:
                if self._ollama_client is None:
                    self._ollama_client = OllamaClient(
                        model=self.settings.ollama_model,
                        base_url=self.settings.ollama_base_url,
                        num_gpu=0 if self.settings.ollama_cpu_only else None,
                    )
        return self._ollama_client

    def build_secure_agentic_service(
        self, conn: Any, *, profile: str | None = None
    ) -> SecureAgenticRAGService:
        store = PgVectorStore(conn)
        sec_repo = SecurityRepository(conn)
        retriever = SecureHybridRetriever(store, self.get_embedder(), sec_repo)
        chat_model = LocalOllamaChatModel(client=self.get_ollama_client())
        cfg = AgenticConfig(
            routing_policy="heuristic",
            retrieval_profile=profile or self.settings.retrieval_profile,
            enable_llm_evidence_grading=self.settings.enable_llm_evidence_grading,
            enable_llm_grounding_check=self.settings.enable_llm_grounding_check,
            max_retrieval_rounds=self.settings.max_retrieval_rounds,
            max_wall_clock_seconds=self.settings.max_wall_clock_seconds,
        )
        return SecureAgenticRAGService(retriever, chat_model, sec_repo, cfg)


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_runtime_conn(container: AppContainer = Depends(get_container)) -> Iterator[Any]:
    conn = container.open_runtime_connection()
    try:
        yield conn
    finally:
        conn.close()


def _extract_bearer(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthenticationError("Missing Bearer access token.")
    token = authorization[7:].strip()
    if not token:
        raise AuthenticationError("Empty Bearer access token.")
    return token


def list_user_workspaces(conn: Any, user_id: str) -> list[dict[str, Any]]:
    """Return active tenant memberships, roles, and effective permissions for `user_id`."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT t.tenant_id, t.display_name
            FROM tenant_memberships m
            JOIN tenants t ON t.tenant_id = m.tenant_id
            WHERE m.user_id = %s AND m.is_active = TRUE AND t.is_active = TRUE
            ORDER BY t.tenant_id ASC;
            """,
            (user_id,),
        )
        tenants = cur.fetchall()
        workspaces: list[dict[str, Any]] = []
        for tid, dname in tenants:
            cur.execute(
                "SELECT role_name FROM membership_roles WHERE tenant_id = %s AND user_id = %s;",
                (tid, user_id),
            )
            roles = sorted(str(r[0]) for r in cur.fetchall())
            perms = sorted(p.value for p in resolve_permissions(set(roles)))
            workspaces.append(
                {
                    "tenant_id": str(tid),
                    "display_name": str(dname),
                    "roles": roles,
                    "permissions": perms,
                }
            )
        return workspaces


def get_current_context(
    request: Request,
    authorization: str | None = Header(default=None),
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    container: AppContainer = Depends(get_container),
    conn: Any = Depends(get_runtime_conn),
) -> SecurityContext:
    """Resolve trusted immutable `SecurityContext` from verified JWT + active DB membership."""
    if container.auth_provider is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication provider is not enabled.",
        )
    token = _extract_bearer(authorization)
    claims = container.auth_provider.verify_token(token)
    sec_repo = SecurityRepository(conn)
    corr_id = getattr(request.state, "correlation_id", uuid.uuid4().hex[:16])

    requested_tenant = (x_tenant_id or "").strip()
    if not requested_tenant:
        ws = list_user_workspaces(conn, claims.subject)
        if not ws:
            raise AuthorizationError("No active tenant membership found for user.")
        requested_tenant = ws[0]["tenant_id"]

    return sec_repo.resolve_security_context(
        provider=claims.provider,
        subject=claims.subject,
        tenant_id=requested_tenant,
        external_tenant_id=claims.external_tenant_id,
        correlation_id=corr_id,
    )


def require_permission(perm: Permission):
    def _dep(ctx: SecurityContext = Depends(get_current_context)) -> SecurityContext:
        ctx.require_permission(perm, action=perm.value)
        return ctx

    return _dep

