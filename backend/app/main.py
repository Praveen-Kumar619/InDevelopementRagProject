"""Phase 7 Production FastAPI application entry point (`uvicorn app.main:app --reload`)."""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.dependencies import AppContainer
from app.api.routers import admin, audit, auth, chat, conversations, documents, evaluations, health
from app.core.config import AppSettings
from app.security.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ResourceAccessDeniedError,
)

logger = logging.getLogger("rag_platform.api")


def create_app(
    *,
    container: AppContainer | None = None,
    settings: AppSettings | None = None,
) -> FastAPI:
    """Create the FastAPI app enforcing restricted runtime DB configuration at startup."""
    cfg = settings or AppSettings.from_env(require_runtime_db=(container is None))
    app_container = container or AppContainer(cfg, verify_db_on_init=True)

    app = FastAPI(
        title=cfg.app_name,
        version="7.0.0",
        docs_url="/docs",
        openapi_url="/openapi.json",
    )
    app.state.container = app_container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Tenant-Id", "X-Request-Id"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        corr_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:16]
        request.state.correlation_id = corr_id
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Request-Id"] = corr_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
            corr_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.exception_handler(AuthenticationError)
    async def auth_error_handler(request: Request, exc: AuthenticationError):
        return JSONResponse(
            status_code=401,
            content={
                "error": "authentication_error",
                "detail": str(exc),
                "correlation_id": getattr(request.state, "correlation_id", None),
            },
        )

    @app.exception_handler(ResourceAccessDeniedError)
    async def resource_denied_handler(request: Request, exc: ResourceAccessDeniedError):
        return JSONResponse(
            status_code=403,
            content={
                "error": "access_denied",
                "detail": str(exc),
                "correlation_id": getattr(request.state, "correlation_id", None),
            },
        )

    @app.exception_handler(AuthorizationError)
    async def authz_error_handler(request: Request, exc: AuthorizationError):
        return JSONResponse(
            status_code=403,
            content={
                "error": "authorization_error",
                "detail": str(exc),
                "correlation_id": getattr(request.state, "correlation_id", None),
            },
        )

    app.include_router(health.router)
    prefix = cfg.api_prefix
    app.include_router(auth.router, prefix=prefix)
    app.include_router(chat.router, prefix=prefix)
    app.include_router(conversations.router, prefix=prefix)
    app.include_router(documents.router, prefix=prefix)
    app.include_router(admin.router, prefix=prefix)
    app.include_router(evaluations.router, prefix=prefix)
    app.include_router(audit.router, prefix=prefix)
    return app


def _default_app() -> FastAPI | None:
    """Only auto-instantiate when `APP_DATABASE_URL` is configured (keeps imports safe for unit tests)."""
    import os

    if os.environ.get("APP_DATABASE_URL", "").strip():
        return create_app()
    return None


app = _default_app()

