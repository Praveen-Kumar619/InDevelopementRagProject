# Enterprise Agentic RAG Platform

A local-first, zero-cost knowledge assistant, built step by step for learning.

## Status
**Implemented and verified (Phase 1, Milestones 1–6.1):**
- Page-level PDF text extraction with collision-free document identity (`document_id`, SHA-256 `content_hash`, version, tenant)
- Text cleaning with conservative compound/acronym hyphen preservation and `raw_text` retention
- Overlapping word-boundary chunking with page-level isolation and collision-free chunk IDs
- Local CPU embedding generation with `sentence-transformers/all-MiniLM-L6-v2` (384 dims), strict shape/norm validation, token-limit rejection, verified model revision pinning, and `--offline` cache mode
- Manual vectorized NumPy cosine similarity search with immutable read-only `VectorIndex` (no duplicate chunk IDs), conservative revision compatibility checks, zero-vector rejection, truncated `MRR@K` metrics, and single-query / interactive CLI modes
- Persistent vector storage with PostgreSQL 17 + pgvector (digest-pinned, bound to `127.0.0.1`), versioned idempotent migrations (`schema_migrations`), `document_pages` source traceability with explicit `text_source` provenance, idempotent content-hash deduplication before embedding generation, atomic document/page/chunk transactions, plain `INSERT` collision protection, mandatory tenant scoping, and isolated temporary-schema DB tests

**Not yet implemented:** Ollama local LLM generation (Milestone 7), LangChain, LangGraph, BM25/hybrid/RRF/reranking, full authentication/RBAC/RLS, RAGAS, FastAPI, or React frontend UI.

## Setup (verified with Python 3.13.5 on Windows)
From the project root:

    # Windows PowerShell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

    # Linux or macOS
    python3 -m venv .venv
    source .venv/bin/activate

    # CPU-only PyTorch (avoids multi-GB CUDA downloads)
    python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r backend/requirements.txt

## Local PostgreSQL + pgvector (Milestones 6–6.1)
1. Copy `.env.example` to `.env` and replace `<replace-with-local-password>` with a local password. Never commit `.env`.
2. Start the localhost-only, digest-pinned container:

       docker compose up -d --wait

3. Set environment variables (matching `.env`):

       $env:DATABASE_URL = "postgresql://rag_user:<your-local-password>@127.0.0.1:5432/rag_db"
       $env:TEST_DATABASE_URL = $env:DATABASE_URL
       $env:HF_HUB_OFFLINE = "1"

4. Inspect and apply safe, versioned schema migrations:

       cd backend
       python -m app.storage.migrations --inspect --dry-run
       python -m app.storage.migrations --apply

5. Ingest, list, query, and compare (note: `--tenant-id` is required):

       python -m app.storage.pgvector_store --tenant-id demo-tenant --ingest ../data/sample_documents --offline
       python -m app.storage.pgvector_store --tenant-id demo-tenant --list
       python -m app.storage.pgvector_store --tenant-id demo-tenant --query "How many vacation days do employees receive?" --top-k 2 --offline
       python -m app.storage.pgvector_store --tenant-id demo-tenant --compare ../data/sample_documents --offline --top-k 3

> **Safety:** Never run `docker compose down -v` if you want to keep indexed documents. Changing `POSTGRES_PASSWORD` in `.env` does not update an already-initialized PostgreSQL volume; use `ALTER USER` inside Postgres instead.

## Offline Mode
After downloading `sentence-transformers/all-MiniLM-L6-v2` once, pass `--offline` to CLI commands (or set `$env:HF_HUB_OFFLINE = "1"` / `export HF_HUB_OFFLINE=1`). This passes `local_files_only=True` to Sentence Transformers so no remote model repository calls are made.

## Run Tests
    cd backend
    python -m pytest -v -m "not integration and not postgres"   # 60 unit tests (<1s)
    $env:HF_HUB_OFFLINE = "1"
    python -m pytest -v -m integration                         # 2 real offline embedding tests
    python -m pytest -v -m postgres                            # 6 isolated temp-schema PostgreSQL tests

Integration tests create and drop their own temporary schema (`rag_test_<id>`) inside `TEST_DATABASE_URL` so development tables in `public` are never modified.

## Layout
- `backend/app/ingestion/` reads, cleans, and chunks documents
- `backend/app/embeddings/` generates validated local dense embeddings
- `backend/app/retrieval/` aligned `VectorIndex`, NumPy cosine search, and evaluation
- `backend/app/storage/` `schema.sql`, versioned `migrations.py`, and `PgVectorStore`
- `backend/tests/` unit, embedding integration, and isolated PostgreSQL tests
- `data/sample_documents/` three fictional two-page PDFs, safe to share
- `docs/` progress, decisions and learning notes
