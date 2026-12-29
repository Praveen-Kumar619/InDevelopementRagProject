# Enterprise Agentic RAG Platform

A local-first, zero-cost knowledge assistant, built step by step for learning.

## Status
**Implemented and tested (Phase 1, Milestones 1–6):**
- Page-level PDF text extraction with collision-free document identity (`document_id`, SHA-256 `content_hash`, version, tenant)
- Text cleaning with conservative compound/acronym hyphen preservation and `raw_text` retention
- Overlapping word-boundary chunking with page-level isolation and collision-free chunk IDs
- Local CPU embedding generation with `sentence-transformers/all-MiniLM-L6-v2` (384 dims), strict shape/norm validation, token-limit enforcement, model revision metadata, and `--offline` cache mode
- Manual vectorized NumPy cosine similarity search with immutable aligned `VectorIndex`, model/revision compatibility checks, zero-vector rejection, truncated `MRR@K` metrics, and single-query / interactive CLI modes
- Persistent vector storage with PostgreSQL 17 + pgvector (`backend/app/storage/schema.sql`, `backend/app/storage/pgvector_store.py`, `docker-compose.yml`), live-verified for exact parity against NumPy retrieval

**Not yet implemented:** LLM generation (Ollama), LangChain, LangGraph, authentication/RBAC, FastAPI, or frontend UI.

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

## Local PostgreSQL + pgvector (Milestone 6)
Requires Docker Desktop (recommended) or native PostgreSQL 17 with the `pgvector` extension:

    Copy-Item .env.example .env
    docker compose up -d
    $env:DATABASE_URL = "postgresql://rag_user:rag_password@localhost:5432/rag_db"
    $env:TEST_DATABASE_URL = $env:DATABASE_URL

    cd backend
    python -m app.storage.pgvector_store --compare ../data/sample_documents --offline --top-k 3
    python -m pytest -v -m postgres

## Offline Mode
After downloading `sentence-transformers/all-MiniLM-L6-v2` once, pass `--offline` to CLI commands (or set `$env:HF_HUB_OFFLINE = "1"` / `export HF_HUB_OFFLINE=1`). This passes `local_files_only=True` to Sentence Transformers so no remote model repository calls are made.

## Run
    cd backend
    python -m pytest -v -m "not integration and not postgres"   # fast unit tests (56 tests)
    $env:HF_HUB_OFFLINE = "1"
    python -m pytest -v -m integration                         # real local model tests (2 tests)
    python -m app.retrieval.vector_search ../data/sample_documents --offline --top-k 2

## Layout
- `backend/app/ingestion/` reads, cleans, and chunks documents
- `backend/app/embeddings/` generates validated local dense embeddings
- `backend/app/retrieval/` aligned `VectorIndex`, NumPy cosine search, and evaluation
- `backend/app/storage/` PostgreSQL + pgvector schema and store module
- `backend/tests/` automated unit, embedding, and optional live postgres tests
- `data/sample_documents/` three fictional two-page PDFs, safe to share
- `docs/` progress, decisions and learning notes
