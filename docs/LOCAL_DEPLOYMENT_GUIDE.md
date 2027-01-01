# Local Deployment Guide (Windows 11 + Docker Desktop + Host Ollama)

The entire Enterprise Agentic RAG Platform runs **100% locally and free** — zero Azure, AWS, GCP, OpenAI, or paid API accounts are required.

## 1. Prerequisites
- **Docker Desktop** (running Linux containers)
- **Ollama** installed locally on the host (`ollama pull llama3:latest`)
- **Python 3.13** virtual environment (for running migrations/bootstrap/tests locally)
- **Node.js 22+** (optional if running frontend in Docker)

## 2. Configure Local Secrets
Copy `.env.example` to `.env` (never commit `.env`):
```powershell
Copy-Item .env.example .env
# Generate a strong 32+ char local JWT secret
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
```
Set `POSTGRES_PASSWORD`, `RAG_APP_PASSWORD`, `RAG_AUTH_PASSWORD`, `RAG_ADMIN_PASSWORD`, and `RAG_JWT_SIGNING_SECRET` in `.env`.

## 3. Database Backup, Migration & Bootstrap
Always back up before applying migrations to an existing database:
```powershell
.\scripts\backup_postgres.ps1
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m app.storage.migrations --inspect --dry-run
.\.venv\Scripts\python.exe -m app.storage.migrations --apply --inspect
.\.venv\Scripts\python.exe -m app.core.bootstrap --app-password "<app-pw>" --demo-password "<demo-pw>"
```

## 4. Start Full Stack with Docker Compose
```powershell
# PostgreSQL only (preserves existing `pgdata` volume)
docker compose up -d

# Full stack (PostgreSQL + FastAPI backend + React/Nginx frontend)
docker compose --profile app up --build -d
```
- **Frontend UI:** `http://127.0.0.1:5173`
- **Backend API & OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Health / Readiness:** `http://127.0.0.1:8000/health/live` & `http://127.0.0.1:8000/health/ready`

## 5. Host-Based Ollama Connectivity
The containerized backend connects to your existing host Ollama instance via `http://host.docker.internal:11434` (`extra_hosts: host.docker.internal:host-gateway`). No duplicate model download is needed.

## 6. Stop / Backup / Restore
```powershell
# Stop containers safely (NEVER use `down -v` unless you intentionally want to wipe data!)
docker compose --profile app down

# Create verified backup
.\scripts\backup_postgres.ps1

# Restore into a separate test database (never overwrite live dev DB during verification)
docker exec rag_pgvector createdb -U rag_user rag_db_restore_test
docker exec rag_pgvector pg_restore -U rag_user -d rag_db_restore_test /tmp/<backup>.dump
```

