# Enterprise Agentic RAG Platform

A local-first, zero-cost knowledge assistant, built step by step for learning.

## Status
**Implemented and verified (Phases 1–6 complete):**
- **Phase 6 Enterprise Security (`backend/app/security/`, migration `008_phase_6_security_and_rls`):** Local dev JWT (`HS256`, disabled by default) + Microsoft Entra ID-compatible (`RS256`, mocked JWKS) auth (`PyJWT==2.15.1`, `bcrypt==5.1.0`, `cryptography==51.0.1`), tenant-scoped granular RBAC, default-restricted `document_acls` with deny precedence, PostgreSQL Row-Level Security (`app_doc_read_allowed()`, restricted `rag_runtime` role `NOBYPASSRLS`), `SecureHybridRetriever` (SQL/RLS + ACL-fingerprinted BM25 cache), `SecureRAGService` (thread ownership + pre-gen ACL revalidation), `SecureDocumentService`, `SecretProvider` (`EnvSecretProvider` + optional `AzureKeyVaultSecretProvider`), and append-oriented redacting `AuditLogger`.
- **Phase 5 RAGAS Evaluation & Regression Gates (`backend/app/evaluation/`):** Genuine local `ragas==0.4.4` (`Faithfulness`, `AnswerRelevancy`, `LLMContextPrecisionWithReference`, `LLMContextRecall`) wrapped around local Ollama + offline `LocalEmbedder` (zero external API keys), versioned dataset `data/eval_phase5/` (14 synthetic docs, 42 questions: 12 tuning / 30 held-out eval), deterministic metrics & `FailureCategory` taxonomy, automated regression checker (`python -m app.evaluation.regression`, exit codes `0`/`1`/`2`), and `.github/workflows/ci-eval.yml`.
- **Phase 4 Agentic RAG (`backend/app/agentic/`):** Genuine `langchain-core==1.9.8` (`Document`, `BaseRetriever`, `BaseChatModel`, `ChatPromptTemplate`) and `langgraph==1.3.6` (`StateGraph` + `InMemorySaver` tenant-scoped checkpointing) orchestrating 11 nodes: query analysis, rewriting/decomposition, adaptive routing (`fixed`/`heuristic`/`llm_adaptive`), revision-aware multi-query retrieval, conditional cross-encoder reranking, relevance/sufficiency grading, bounded corrective retrieval, grounded generation, deterministic + optional LLM citation/grounding validation, and safe abstention with structured execution traces and CLI (`python -m app.agentic.service`).
- Unified multi-format document loading (`DocumentLoaderRegistry`, `LoadedDocument`, `SourceUnit`, `SourceLocation`, `TableRecord`) supporting **PDF**, **DOCX** (`python-docx==1.2.0`), **TXT** (UTF-8 / UTF-8-BOM with strict decoding and line ranges), and **PNG / JPEG** images
- Local **Tesseract OCR** (`pytesseract==0.3.13`, `Pillow==13.0.0`, optional fallback for scanned/mixed PDFs and images, blank-page detection, CER/WER evaluation)
- Structured **table extraction** for PDF (PyMuPDF `find_tables()`) and DOCX, header-aware row serialization, and row-boundary oversized table splitting
- Four configurable **chunking strategies** (`fixed`, `token`, `recursive`, `semantic`) with model token-limit enforcement and extraction/chunking-aware deduplication (`006_phase_2_1_integrity`)
- **Phase 3 & 3.1 Hybrid Retrieval & Reranking:** Tenant- and profile-scoped **BM25** (`rank-bm25==0.2.2`, Unicode + compound identifier tokenizer, tokenless-corpus safety, PostgreSQL revision-validated `BM25IndexManager` via migration `007_phase_3_1_corpus_revisions`), hardened **Reciprocal Rank Fusion** (`k=60`, per-method deduplication keeping best valid rank, strict metadata/score/rank checks), thread-safe lazy local **Cross-Encoder** reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2` with strict output validation, truncation reporting, and RRF fallback), reusable `HybridRetriever` (`dense`, `bm25`, `hybrid`, `hybrid_rerank`, `with_store()`), lightweight dict-returning `LangChainRetrieverAdapter`, and full stage diagnostics in `rag_pipeline`
- Page-level PDF text extraction with collision-free document identity (`document_id`, SHA-256 `content_hash`, version, tenant)
- Text cleaning with conservative compound/acronym hyphen preservation and `raw_text` retention
- Overlapping word-boundary chunking with page-level isolation and collision-free chunk IDs
- Local CPU embedding generation with `sentence-transformers/all-MiniLM-L6-v2` (384 dims), strict shape/norm validation, token-limit rejection, verified model revision pinning, and `--offline` cache mode
- Manual vectorized NumPy cosine similarity search with immutable read-only `VectorIndex` (no duplicate chunk IDs), conservative revision compatibility checks, zero-vector rejection, truncated `MRR@K` metrics, and single-query / interactive CLI modes
- Persistent vector storage with PostgreSQL 17 + pgvector (digest-pinned, bound to `127.0.0.1`), versioned idempotent migrations (`schema_migrations`), `document_pages` source traceability with explicit `text_source` provenance, idempotent content-hash deduplication before embedding generation, atomic document/page/chunk transactions, plain `INSERT` collision protection, mandatory tenant scoping, and isolated temporary-schema DB tests
- End-to-end basic local RAG generation with Ollama (`backend/app/generation/`): loopback-only endpoint enforcement (blocks remote hosts, redirects, and proxies by default), defense-in-depth generation-boundary tenant checks, XML-delimited `<source>` context builder (dedupes chunk IDs, skips empty chunks, honors char budget), strict `AnswerStatus` (`ANSWERED`, `INSUFFICIENT_EVIDENCE`, `INVALID_OUTPUT`, `LLM_ERROR`), rejection of empty/uncited/unknown-citation/mixed-abstention/truncated outputs, standardized abstention, and full citation metadata. *(Note: valid `[S#]` references verify reference integrity only, not automated semantic faithfulness.)*

**Not yet implemented:** Production FastAPI backend & React frontend (Phase 7), live Azure Entra ID & Key Vault deployment, and 5,000+ doc ANN scaling.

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
       python -m app.storage.pgvector_store --tenant-id demo-tenant --ingest ../data/eval_phase2_v2/corpus --chunking-strategy token --max-tokens 180 --token-overlap 24 --retrieval-profile phase21-token --offline
       python -m app.storage.pgvector_store --tenant-id demo-tenant --list
       python -m app.storage.pgvector_store --tenant-id demo-tenant --query "How many vacation days do employees receive?" --top-k 2 --offline
       python -m app.storage.pgvector_store --tenant-id demo-tenant --compare ../data/sample_documents --offline --top-k 3

> **Safety:** Never run `docker compose down -v` if you want to keep indexed documents. Changing `POSTGRES_PASSWORD` in `.env` does not update an already-initialized PostgreSQL volume; use `ALTER USER` inside Postgres instead.

## Offline Mode
After downloading `sentence-transformers/all-MiniLM-L6-v2` once, pass `--offline` to CLI commands (or set `$env:HF_HUB_OFFLINE = "1"` / `export HF_HUB_OFFLINE=1`). This passes `local_files_only=True` to Sentence Transformers so no remote model repository calls are made.

## Run Phase 5.1 Resumable Evaluation, Regression Gate & Baseline Promotion
    cd backend
    python -m app.evaluation.runner --configs B_hybrid_rerank_rag --metrics faithfulness answer_relevancy context_precision context_recall --subset-ids e01 e17 e28 --output-dir ../docs/phase5_1_candidate --resume
    python -m app.evaluation.regression --baseline ../docs/phase5_regression_baseline.json --candidate ../docs/phase5_benchmark_results.json --config B_hybrid_rerank_rag --require-ragas faithfulness context_recall
    python -m app.evaluation.baseline --candidate ../docs/phase5_1_candidate/benchmark_results.json --config B_hybrid_rerank_rag --approve-to ../docs/approved_baseline.json

## Run Phase 4 Stateful Agentic RAG (LangChain + LangGraph)
    cd backend
    python -m app.agentic.service --tenant-id phase2-demo --retrieval-profile phase21-token --query "How much paid sick leave is available?" --routing-policy heuristic --offline --cpu --trace
    python -m app.agentic.service --tenant-id phase2-demo --retrieval-profile phase21-token --query "How many annual leave days do full-time employees receive?" --query "What about part-time employees?" --thread-id demo-conv --offline --cpu --trace

## Run End-to-End Basic RAG (Milestone 7)
Requires a running local Ollama server (tested with `ollama 0.40.26` and `llama3:latest`):

    cd backend
    python -m app.generation.rag_pipeline --tenant-id phase2-demo --retrieval-profile phase21-token --retrieval-mode hybrid_rerank --query "How much paid sick leave is available?" --top-k 3 --offline --cpu --diagnostics
    python -m app.generation.rag_pipeline --tenant-id m61-verify --demo --top-k 2 --offline --cpu

Pass `--cpu` if your Windows Ollama build hits a CUDA initialization error.

## Run Tests (deduplicated marker groups)
    cd backend
    python -m pytest -v -m "not integration and not postgres and not ollama and not ocr and not reranker"   # 98 unit tests
    $env:HF_HUB_OFFLINE = "1"
    python -m pytest -v -m "integration and not postgres and not ocr and not ollama and not reranker"       # 4 offline embedding tests
    python -m pytest -v -m "ocr and not postgres and not ollama"                                             # 1 live OCR evaluation test
    python -m pytest -v -m "reranker and not postgres and not ollama"                                        # 1 live Cross-Encoder test
    python -m pytest -v -m "postgres and not ollama"                                                         # 13 isolated PostgreSQL tests
    $env:OLLAMA_CPU = "1"
    python -m pytest -v -m ollama                                                                            # 2 live Ollama tests (incl. pgvector->Ollama E2E)

*(Total unique tests: **172** — including Phase 6 auth, RBAC, ACL, real PostgreSQL `rag_runtime` RLS, reranker spy, and live Ollama HR-vs-employee security demo.)*

Integration tests create and drop their own temporary schema (`rag_test_<id>`) inside `TEST_DATABASE_URL` so development tables in `public` are never modified.

## Layout
- `backend/app/ingestion/` reads, cleans, and chunks documents
- `backend/app/embeddings/` generates validated local dense embeddings
- `backend/app/retrieval/` aligned `VectorIndex`, NumPy cosine search, and evaluation
- `backend/app/storage/` `schema.sql`, versioned `migrations.py`, and `PgVectorStore`
- `backend/app/generation/` Ollama client, grounding prompts, citation extraction, and basic RAG pipeline
- `backend/tests/` unit, embedding integration, isolated PostgreSQL, and Ollama RAG tests
- `data/sample_documents/` three fictional two-page PDFs, safe to share
- `docs/` progress, decisions and learning notes
