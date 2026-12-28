# Enterprise Agentic RAG Platform

A local-first, zero-cost knowledge assistant, built step by step for learning.

## Status
**Implemented and tested (Phase 1, Milestones 1–5):**
- Page-level PDF text extraction with collision-free document identity (`document_id`, SHA-256 `content_hash`, version, tenant)
- Text cleaning with conservative compound/acronym hyphen preservation and `raw_text` retention
- Overlapping word-boundary chunking with page-level isolation and collision-free chunk IDs
- Local CPU embedding generation with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) and tokenizer truncation detection
- Manual vectorized NumPy cosine similarity search with Top-K ranking, deterministic tie-breaking, and preliminary `Recall@K` / `MRR` evaluation

**Not yet implemented:** persistent vector storage (PostgreSQL/pgvector), LLM generation (Ollama), LangChain, LangGraph, authentication/RBAC, FastAPI, or frontend UI.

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
    python -m pytest -v -m "not integration"     # fast unit tests (41 tests)
    $env:HF_HUB_OFFLINE = "1"                    # run offline from local model cache
    python -m pytest -v -m integration           # real local model tests (2 tests)
    python -m app.ingestion.pdf_loader ../data/sample_documents
    python -m app.ingestion.chunker ../data/sample_documents
    python -m app.embeddings.embedder ../data/sample_documents
    python -m app.retrieval.vector_search ../data/sample_documents --top-k 2

## Layout
- `backend/app/ingestion/` reads, cleans, and chunks documents
- `backend/app/embeddings/` generates local dense embeddings with Sentence Transformers
- `backend/app/retrieval/` performs manual NumPy vector similarity search and evaluation
- `backend/tests/` automated unit and integration tests
- `data/sample_documents/` three fictional two-page PDFs, safe to share
- `docs/` progress, decisions and learning notes
