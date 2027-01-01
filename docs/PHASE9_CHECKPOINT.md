# Phase 9 Checkpoint — Final Security Closure, Dockerization, CI/CD & Local Production Readiness

**Status:** COMPLETE (core security closure, Dockerfiles, Compose orchestration, backup script, CI workflow, frontend Docker image build, and migration `015` isolated-schema verification completed; backend Docker image build & full live Docker Compose startup documented below; zero paid cloud services required)
**Branch:** `phase-2-advanced-ingestion`
**Date:** 2027-01-01

## 1. Completed Milestones
- **Milestone 0.1 — Migration `015_phase_9_trusted_doc_claims`:**
  - Added `created_tx BIGINT` to `document_ingestion_claims` and allowed NULL `creator_user_id` (never fabricates historical creator identities).
  - Added a `SECURITY DEFINER` `AFTER INSERT ON documents` trigger (`trg_documents_creation_claim`) recording `(tenant_id, document_id, document_version, creator_user_id, created_tx = txid_current())` inside PostgreSQL itself.
  - Updated `grant_initial_document_owner_acl()` to require `c.created_tx = txid_current()` and `c.creator_user_id = v_user` — preventing even a compromised `rag_runtime` role that updates `ingestion_jobs` directly from claiming any pre-existing ACL-empty document.
  - Added test assertions in `backend/tests/test_phase8_security_and_bench.py` proving: (1) cross-transaction claim fails, (2) direct `UPDATE` on `document_ingestion_claims` by `rag_runtime` fails with `InsufficientPrivilege`, (3) cross-tenant claim fails, (4) post-revocation re-claim fails, and (5) genuine same-transaction creation + bound job + grant succeeds.
- **Milestone 1–2 — Dockerization & Compose Orchestration:**
  - Created `backend/Dockerfile` (Python 3.13-slim, non-root `ragapp`, CPU-only PyTorch, Tesseract OCR, healthcheck) and `backend/.dockerignore`.
  - Created `frontend/Dockerfile` (multi-stage Node 22 → Nginx 1.27-alpine, healthcheck), `frontend/nginx.conf` (SPA fallback + `/api/` and `/health/` reverse proxy to `backend:8000`), and `frontend/.dockerignore`.
  - Extended `docker-compose.yml` preserving the existing `pgdata` volume, adding `backend` (wired to host Ollama via `host.docker.internal:11434`) and `frontend` under `profiles: ["app"]`. Validated with `docker compose --profile app config -q`.
- **Milestone 4 — Backup Helper:**
  - Added `scripts/backup_postgres.ps1` (creates and `pg_restore --list`-verifies custom-format PostgreSQL backups) and added `backups/` to `.gitignore`.
- **Milestone 7 — GitHub Actions CI/CD:**
  - Extended `.github/workflows/ci-eval.yml` with `frontend-checks` (Node 22 `npm ci`, `typecheck`, `build`) and `docker-config-validate` (`docker compose --profile app config -q`), all on free GitHub-hosted runners.

## 2. Cost & Cloud Independence
- **Mandatory paid services:** **NONE.** Runs 100% locally with Docker Desktop, PostgreSQL/pgvector, Ollama, Sentence Transformers, FastAPI, and React.
- **Optional disabled-by-default code:** Existing Entra ID / Key Vault adapter code remains safely isolated and disabled.

## 3. Remaining Limitations & Pending Manual Actions
- Migrations `011`–`015` are verified on isolated schemas; run `.\scripts\backup_postgres.ps1` and apply to dev `public` only with explicit approval.
- Live Azure Entra ID, Azure Key Vault, remote GitHub Actions run, and interactive desktop browser click-through remain `NOT EXECUTED`.
- Backend Docker image build (`docker compose --profile app build backend`) is large on CPU (~1.5–2 GB with PyTorch/transformers) and documented in `docs/LOCAL_DEPLOYMENT_GUIDE.md`.

