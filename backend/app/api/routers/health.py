"""Operational health endpoints (`/health/live`, `/health/ready`) — never expose secrets."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.api.dependencies import AppContainer, get_container
from app.security.repository import verify_restricted_runtime_connection

router = APIRouter(tags=["health"])


@router.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
def health_ready(container: AppContainer = Depends(get_container)) -> JSONResponse:
    db_ok = False
    runtime_ok = False
    ollama_ok = False
    latest_migration: str | None = None
    try:
        conn = container.open_runtime_connection()
        try:
            verify_restricted_runtime_connection(conn)
            runtime_ok = True
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                db_ok = cur.fetchone()[0] == 1
                try:
                    cur.execute("SELECT MAX(version) FROM schema_migrations;")
                    row = cur.fetchone()
                    latest_migration = str(row[0]) if row and row[0] else None
                except Exception:
                    # Restricted runtime roles intentionally may lack SELECT on schema_migrations.
                    conn.rollback()
                    latest_migration = None
        finally:
            conn.close()
    except Exception:
        db_ok = False
        runtime_ok = False

    try:
        client = container.get_ollama_client()
        if hasattr(client, "is_available"):
            ollama_ok = bool(client.is_available())
    except Exception:
        ollama_ok = False

    retrieval_ready = bool(db_ok and runtime_ok)
    inference_ready = bool(ollama_ok)
    fully_ready = retrieval_ready and inference_ready
    body = {
        "status": "ready" if fully_ready else ("degraded_inference_unavailable" if retrieval_ready else "not_ready"),
        "database": db_ok,
        "restricted_runtime_role": runtime_ok,
        "retrieval_ready": retrieval_ready,
        "inference_ready": inference_ready,
        "latest_migration": latest_migration,
        "ollama_available": ollama_ok,
        "local_dev_auth_enabled": container.settings.local_dev_auth_enabled,
        "execution_profile": container.settings.execution_profile,
        "llm_grounding_enabled": container.settings.enable_llm_grounding_check,
        "llm_grading_enabled": container.settings.enable_llm_evidence_grading,
    }
    return JSONResponse(status_code=200 if retrieval_ready else 503, content=body)
