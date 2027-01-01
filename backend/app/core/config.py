"""Centralized Phase 7 FastAPI configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from app.embeddings.embedder import DEFAULT_MODEL_NAME
from app.generation.ollama_client import DEFAULT_OLLAMA_MODEL
from app.security.repository import get_app_database_url


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class AppSettings:
    """Immutable application settings. Fails closed on unsafe runtime DB configuration."""

    app_name: str = "Enterprise Agentic RAG Platform"
    api_prefix: str = "/api/v1"
    app_database_url: str = ""
    auth_database_url: str = ""  # Narrowly scoped `rag_auth` DB URL (password check only)
    admin_database_url: str = ""  # Narrowly scoped `rag_admin` DB URL (RBAC/groups/ACLs only)
    execution_profile: str = "fast_local"  # "fast_local" | "fully_verified"
    local_dev_auth_enabled: bool = False
    jwt_signing_secret: str = ""
    jwt_issuer: str = "rag-platform-local"
    jwt_audience: str = "rag-platform-api"
    jwt_ttl_seconds: int = 3600
    cors_origins: tuple[str, ...] = (
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    )
    upload_max_bytes: int = 25 * 1024 * 1024  # 25 MB
    max_login_attempts_per_window: int = 10
    login_window_seconds: int = 60
    embedding_model_name: str = DEFAULT_MODEL_NAME
    offline_models: bool = True
    ollama_base_url: str | None = None
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_cpu_only: bool = False
    docs_dir: Path = field(default_factory=lambda: _repo_root() / "docs")
    retrieval_profile: str = "default"
    enable_llm_evidence_grading: bool = False
    enable_llm_grounding_check: bool = False
    max_retrieval_rounds: int = 2
    max_wall_clock_seconds: float = 90.0

    @classmethod
    def from_env(cls, *, require_runtime_db: bool = True) -> AppSettings:
        app_db_url = (
            get_app_database_url(strict=True)
            if require_runtime_db
            else os.environ.get("APP_DATABASE_URL", "").strip()
        )
        cors_raw = os.environ.get("RAG_CORS_ORIGINS", "").strip()
        cors_origins = (
            tuple(o.strip() for o in cors_raw.split(",") if o.strip())
            if cors_raw
            else ("http://127.0.0.1:5173", "http://localhost:5173")
        )
        exec_profile = os.environ.get("RAG_EXECUTION_PROFILE", "fast_local").strip().lower()
        if exec_profile not in ("fast_local", "fully_verified"):
            exec_profile = "fast_local"
        llm_grading = _env_bool("RAG_ENABLE_LLM_GRADING", exec_profile == "fully_verified")
        llm_grounding = _env_bool("RAG_ENABLE_LLM_GROUNDING", exec_profile == "fully_verified")
        return cls(
            app_database_url=app_db_url,
            auth_database_url=os.environ.get("AUTH_DATABASE_URL", "").strip(),
            admin_database_url=os.environ.get("ADMIN_DATABASE_URL", "").strip(),
            execution_profile=exec_profile,
            local_dev_auth_enabled=_env_bool("RAG_LOCAL_DEV_AUTH_ENABLED", False),
            jwt_signing_secret=os.environ.get("RAG_JWT_SIGNING_SECRET", "").strip(),
            jwt_issuer=os.environ.get("RAG_JWT_ISSUER", "rag-platform-local").strip(),
            jwt_audience=os.environ.get("RAG_JWT_AUDIENCE", "rag-platform-api").strip(),
            jwt_ttl_seconds=int(os.environ.get("RAG_JWT_TTL_SECONDS", "3600")),
            cors_origins=cors_origins,
            upload_max_bytes=int(os.environ.get("RAG_UPLOAD_MAX_BYTES", str(25 * 1024 * 1024))),
            embedding_model_name=os.environ.get("RAG_EMBEDDING_MODEL", DEFAULT_MODEL_NAME).strip(),
            offline_models=_env_bool("RAG_OFFLINE_MODELS", True),
            ollama_base_url=os.environ.get("OLLAMA_BASE_URL") or None,
            ollama_model=os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip(),
            ollama_cpu_only=_env_bool("OLLAMA_CPU", False),
            retrieval_profile=os.environ.get("RAG_DEFAULT_PROFILE", "default").strip(),
            enable_llm_evidence_grading=llm_grading,
            enable_llm_grounding_check=llm_grounding,
            max_retrieval_rounds=int(os.environ.get("RAG_MAX_RETRIEVAL_ROUNDS", "2")),
            max_wall_clock_seconds=float(os.environ.get("RAG_MAX_WALL_CLOCK_SECONDS", "90.0")),
        )

