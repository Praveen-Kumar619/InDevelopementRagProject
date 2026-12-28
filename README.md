# Enterprise Agentic RAG Platform

A local-first, zero-cost knowledge assistant, built step by step for learning.

## Status
PDF text extraction, text cleaning and chunking are written. There is no search or answering yet.

## Setup (tested with Python 3.13.9)
From the project root:

    # Windows PowerShell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

    # Linux or macOS
    python3 -m venv .venv
    source .venv/bin/activate

    python -m pip install -r backend/requirements.txt

## Run
    cd backend
    python -m pytest -v
    python -m app.ingestion.pdf_loader ../data/sample_documents
    python -m app.ingestion.chunker ../data/sample_documents

## Layout
- `backend/app/ingestion/` reads documents
- `backend/tests/` automated tests
- `data/sample_documents/` three fictional two-page PDFs, safe to share
- `docs/` progress, decisions and learning notes
