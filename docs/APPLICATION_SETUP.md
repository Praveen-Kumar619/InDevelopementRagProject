# Phase 7 Application Setup Guide (Windows 11 PowerShell)

## 1. Prerequisites
- Existing Docker Desktop PostgreSQL + pgvector container (`rag_pgvector`) on `127.0.0.1:5432`
- Existing Python `.venv` with `backend/requirements.txt` installed
- Node.js 20+ and npm (verified on `v24.18.0` / `11.16.0`)
- Existing Ollama server (`llama3:latest`) on `127.0.0.1:11434`

## 2. Database Migration & Local Bootstrap
```powershell
$env:PYTHONPATH = "backend"
# Dry-run pending migrations first
.\.venv\Scripts\python.exe -m app.storage.migrations --inspect --dry-run
# Apply migration 011 after verifying backup
.\.venv\Scripts\python.exe -m app.storage.migrations --apply --inspect
# Bootstrap restricted runtime role + demo tenant/users (choose strong local passwords!)
.\.venv\Scripts\python.exe -m app.core.bootstrap --app-password "<app-pw>" --demo-password "<demo-pw>"
```

## 3. Start Backend (FastAPI)
```powershell
$env:PYTHONPATH = "backend"
$env:APP_DATABASE_URL = "postgresql://rag_app_login:<app-pw>@127.0.0.1:5432/rag_db"
$env:AUTH_DATABASE_URL = "postgresql://rag_user:<owner-pw>@127.0.0.1:5432/rag_db"
$env:RAG_LOCAL_DEV_AUTH_ENABLED = "1"
$env:RAG_JWT_SIGNING_SECRET = (.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))")
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

## 4. Start Frontend (React + Vite)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://127.0.0.1:5173`. Demo accounts created by bootstrap:
- `admin@acme.local` (`tenant_admin`)
- `manager@acme.local` (`document_manager`)
- `hr@acme.local` (`knowledge_reader`, member of `grp-hr`)
- `employee@acme.local` (`knowledge_reader`)
- `auditor@acme.local` (`auditor`)
- `user@globex.local` (`knowledge_reader` in `globex-corp`)

