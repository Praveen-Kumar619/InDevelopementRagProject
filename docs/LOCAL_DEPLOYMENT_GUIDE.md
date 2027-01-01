# Local Deployment Guide (Windows 11 + Docker Desktop + Host Ollama)

The entire Enterprise Agentic RAG Platform runs **100% locally and free** — zero Azure, AWS, GCP, OpenAI, or paid API accounts are required.

## 1. Prerequisites
- **Docker Desktop** (Linux containers running)
- **Ollama** installed locally on Windows host (`ollama pull llama3:latest`)
- **Python 3.13** `.venv` (for migrations, bootstrap, and local tests)
- **Node.js 22+** (optional if running frontend inside Docker)

## 2. Configure Local Secrets (`.env`)
```powershell
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
```
Replace all `<replace-with-...>` placeholders in `.env` with strong local values (`POSTGRES_PASSWORD`, `RAG_APP_PASSWORD`, `RAG_AUTH_PASSWORD`, `RAG_ADMIN_PASSWORD`, `RAG_JWT_SIGNING_SECRET`). Docker Compose **refuses to start** if required secrets are missing.

### Loading `.env` into PowerShell for Host Commands
```powershell
Get-Content .env | Where-Object { $_ -match "^[A-Z_]+=" } | ForEach-Object {
    $parts = $_ -split "=", 2
    Set-Item -Path "Env:$($parts[0])" -Value $parts[1]
}
```

## 3. Backup, Migration & 3-Role Bootstrap
```powershell
# 1. Start PostgreSQL (preserves existing `pgdata` volume)
docker compose up -d

# 2. Verify and create a host-side backup (checks exit codes & non-empty file!)
.\scripts\backup_postgres.ps1

# 3. Inspect / dry-run / apply pending migrations (after approval)
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m app.storage.migrations --inspect --dry-run
.\.venv\Scripts\python.exe -m app.storage.migrations --apply --inspect

# 4. Provision ALL 3 restricted DB roles (`rag_app_login`, `rag_auth_login`, `rag_admin_login`) + demo accounts
.\.venv\Scripts\python.exe -m app.core.bootstrap `
    --app-password $env:RAG_APP_PASSWORD `
    --auth-password $env:RAG_AUTH_PASSWORD `
    --admin-password $env:RAG_ADMIN_PASSWORD `
    --demo-password "<choose-demo-password>"
```

## 4. Build & Start Full Stack (Docker Compose)
```powershell
# Build backend & frontend images
docker compose --profile app build

# One-time model cache initialization inside backend container (populates persistent `hf_cache` volume)
docker compose --profile app run --rm backend python -m app.core.prepare_models

# Start full local stack
docker compose --profile app up -d
```
- **Frontend UI:** `http://127.0.0.1:5173`
- **Backend API & OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Liveness / Readiness:** `http://127.0.0.1:8000/health/live` & `http://127.0.0.1:8000/health/ready`

## 5. Safe Backup Restore Verification (Separate Test DB)
```powershell
$backup = "backups\rag_db_YYYYMMDD_HHMMSS.dump"
docker cp $backup rag_pgvector:/tmp/restore_test.dump
docker exec rag_pgvector createdb -U rag_user rag_db_restore_test
docker exec rag_pgvector pg_restore -U rag_user -d rag_db_restore_test /tmp/restore_test.dump
docker exec rag_pgvector psql -U rag_user -d rag_db_restore_test -c "SELECT COUNT(*) FROM documents;"
docker exec rag_pgvector rm -f /tmp/restore_test.dump
```

## 6. Stopping Safely
```powershell
# Stops containers while preserving `pgdata` and `hf_cache` volumes
docker compose --profile app down
```
*(Never run `docker compose down -v` unless you intentionally want to delete all database data and model caches.)*
