# Enterprise Agentic RAG Platform

A local-first, zero-cost knowledge assistant, built step by step for learning.

## Status
**Implemented and tested (Phase 1, Milestones 1–4):**
- Page-level PDF text extraction with collision-free document identity (`document_id`, SHA-256 `content_hash`, version, tenant)
- Text cleaning with conservative compound/acronym hyphen preservation and `raw_text` retention
- Overlapping word-boundary chunking with page-level isolation and collision-free chunk IDs
- Local CPU embedding generation with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) and tokenizer truncation detection

**Not yet implemented:** vector similarity search, persistent vector storage (PostgreSQL/pgvector), LLM generation (Ollama), LangChain, LangGraph, authentication/RBAC, FastAPI, or frontend UI.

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

## Run
    cd backend
    python -m pytest -v -m "not integration"   # fast unit tests (33 tests)
    python -m pytest -v -m integration         # real local model test (1 test)
    python -m app.ingestion.pdf_loader ../data/sample_documents
    python -m app.ingestion.chunker ../data/sample_documents
    python -m app.embeddings.embedder ../data/sample_documents

## Layout
- `backend/app/ingestion/` reads, cleans, and chunks documents
- `backend/app/embeddings/` generates local dense embeddings with Sentence Transformers
- `backend/tests/` automated unit and integration tests
- `data/sample_documents/` three fictional two-page PDFs, safe to share
- `docs/` progress, decisions and learning notes
