# Progress

## Completed (verified on Windows, Python 3.13.5, project `.venv`)
- **Milestone 1 — PDF extraction:** Page-level extraction via PyMuPDF with blank/missing/corrupted/password-protected handling, UUID4 `document_id`, SHA-256 `content_hash`, `document_version`, and `tenant_id`.
- **Milestone 2 — Text cleaning:** Unicode normalization, ligature/soft-hyphen/control-character cleanup, whitespace normalization, conservative compound/acronym hyphen preservation, and original `raw_text` retention.
- **Milestone 3 — Chunking:** Overlapping word-boundary chunking (800 chars, 150 overlap) strictly within page boundaries, collision-free chunk IDs (`{document_id}:v{version}:p{page}:c{index}`).
- **Milestone 4 — Local embedding generation:** `LocalEmbedder` backed by `sentence-transformers/all-MiniLM-L6-v2` (384 dims, CPU-only `torch==2.16.0+cpu`, `sentence-transformers==6.3.0`), offline cache mode (`--offline` / `HF_HUB_OFFLINE=1`).
- **Milestone 5 & 5.1 — Manual NumPy vector retrieval & reliability:** Vectorized cosine similarity, immutable read-only `VectorIndex` (duplicate `chunk_id` rejection), strict shape/norm/finite validation, pre-encoding token-limit rejection (`TokenLimitExceededError`), zero-vector rejection, truncated `MRR@K` metrics (`Recall@1=0.8333`, `Recall@3=1.0000`, `MRR@3=0.9167` on 6 synthetic queries), `--query` and `--interactive` CLI modes.
- **Milestone 6 — Persistent vector storage (PostgreSQL 17 + pgvector):** Docker Compose (`pgvector/pgvector:pg17`), `psycopg[binary]==3.3.11`, `pgvector==0.5.1`, exact cosine similarity (`1 - (embedding <=> query)`), NumPy-vs-pgvector comparison utility.
- **Milestone 6.1 — PostgreSQL + pgvector reliability and security fixes (verified live):**
  - Bound PostgreSQL port strictly to `127.0.0.1`, removed insecure fallback passwords from `docker-compose.yml`, pinned image by SHA-256 digest (`sha256:5b07d56d...`).
  - Added versioned, transactional, idempotent schema migrations (`backend/app/storage/migrations.py`, `schema_migrations`) with `001_initial_schema`, `002_milestone_6_1_integrity`, and `003_milestone_6_1_provenance`.
  - Added `document_pages` table with explicit `text_source` provenance (`'extracted'` vs `'reconstructed_legacy_chunks'`) and tenant-aware composite primary/foreign keys (`tenant_id, document_id, document_version, page_number`).
  - Implemented tenant-scoped content-hash + config deduplication before embedding generation (`uq_documents_tenant_content_config`), atomic single-transaction ingestion (`ingest_document()`), plain `INSERT INTO chunks` collision protection (`ChunkConflictError`), complete page-set validation (`1..total_pages`), and strict document/page/chunk metadata consistency checks.
  - Enforced mandatory `tenant_id` and verified non-empty `model_revision` across `LocalEmbedder`, `VectorIndex`, and `PgVectorStore` (`assert_models_compatible()` rejects `None` revisions).
  - Fixed `pgvector` `Vector.to_numpy()` decoding in `load_tenant_index()` and fixed `"dimensions"` validation error wording.
  - Fixed `inspect_database()` cross-tenant mismatch query to join on `tenant_id`.
  - Updated `--compare <folder>` to idempotently ensure the specified corpus is indexed and report search-only latency separately from embedding generation.
  - Isolated PostgreSQL tests into per-test temporary schemas (`rag_test_<id>`), keeping development data in `public` untouched.
  - **Verified test results:**
    - Unit tests (`pytest -v -m "not integration and not postgres"`): **60 passed in 0.84s**
    - Real offline embedding tests (`pytest -v -m integration`): **2 passed in 18.05s**
    - Isolated live PostgreSQL tests (`pytest -v -m postgres`): **6 passed in 13.60s**
    - **Total: 68 passed, 0 failed, 0 skipped, 0 warnings**
  - **Persistence & deduplication verification (`tenant='m61-verify'`):**
    - Initial ingest: 3 docs, 6 pages, 6 chunks (`rev=1110a243fdf4706b3f48f1d95db1a4f5529b4d41`).
    - Container restarted without volume deletion (`docker restart rag_pgvector`, healthy).
    - Fresh Python `--list` and `--query` returned identical IDs, counts, and top-2 scores (`0.5513`, `0.5301`) without re-ingesting.
    - Repeated `--ingest`: **3/3 `[SKIPPED] (already_indexed)`**; counts unchanged (`3 docs, 6 pages, 6 chunks`).
  - **NumPy vs pgvector parity (`tenant='m61-verify'`, 7 demo queries, top-3):**
    - Exact rank match: **7/7**, Top-3 overlap: **3/3**, max score diff: **`0.00000009`**.
    - Preliminary evaluation (6 answerable queries, tiny 3-PDF / 6-chunk corpus): `Recall@1=0.8333`, `Recall@3=1.0000`, `MRR@3=0.9167`.
    - Mean search-only latency (excl. embedding generation): NumPy `0.351 ms/query` vs pgvector `7.431 ms/query` (tiny corpus dominated by localhost TCP round-trip).
- **Milestone 7 — Basic local RAG generation (Ollama + grounded citations) — complete & live-verified:**
  - Implemented `backend/app/generation/` with zero extra Python dependencies:
    - `prompts.py` — bounded context construction (`[S1]`, `[S2]` source blocks), strict grounding system prompt with prompt-injection hygiene, citation extraction + unknown-tag flagging, and abstention detection.
    - `ollama_client.py` — minimal stdlib HTTP client for local Ollama `/api/chat` and `/api/tags`, with optional `num_gpu=0` (`--cpu`) support.
    - `rag_pipeline.py` — `answer_from_results()`, `run_pgvector_rag()`, `format_rag_answer()`, and CLI (`--tenant-id`, `--query`, `--demo`, `--llm-model`, `--offline`, `--cpu`).
  - Added `backend/tests/test_rag_pipeline.py` (6 fast unit tests + 1 live `@pytest.mark.ollama` integration test).
  - **Verified test results:**
    - Unit tests (`pytest -v -m "not integration and not postgres and not ollama"`): **66 passed in 1.32s**
    - Live Ollama integration test (`OLLAMA_CPU=1 pytest -v -m ollama`, `llama3:latest`): **1 passed in 20.50s**
  - **Live 7-query end-to-end RAG demo (`tenant='m61-verify'`, `llama3:latest`, `--cpu`, `top_k=2`):**
    - 5/6 answerable queries **ANSWERED** with exact `[S1]` page-level citations and correct facts (`10 days`, `30 days`, `Finance head`, `15 minutes`, `5 working days`).
    - *"What is the company's maternity leave policy?"* (unsupported): **ABSTAINED** cleanly (0 citations, no hallucination).
    - *"How many vacation days do employees receive?"*: **ABSTAINED** under strict grounding because source text says *"annual leave"* (18 days) rather than *"vacation days"* (and rank-1 was *sick leave*). Clear motivation for query rewriting and hybrid search in Phases 3 & 5.
  - **This completes Phase 1 (basic end-to-end local RAG).**

## Planned (not yet implemented)
- Phase 2: Advanced ingestion (DOCX, TXT, OCR, table extraction, token-aware/semantic chunking).
- Phase 3: BM25, hybrid search, RRF, cross-encoder reranking.
- Phase 4+: LangChain, LangGraph agentic orchestration, authentication/RBAC/RLS, RAGAS, FastAPI, React UI, Docker/CI.

## Known limitations
- Tenant scoping is currently application-enforced (foundational only), **not** full enterprise authentication, RBAC, document ACLs, or PostgreSQL Row-Level Security (planned for Phase 6).
- Existing pre-6.1 legacy documents in the dev DB (`demo-tenant`, `test-tenant`) have `NULL model_revision` and pages marked `reconstructed_legacy_chunks`; they are intentionally excluded from verified-revision search until explicitly re-indexed.
- Character-based chunking (800 chars, 150 overlap) is not yet token-aware; chunks exceeding 256 tokens are rejected (`TokenLimitExceededError`) rather than silently truncated.
- Heuristic hyphen handling at line breaks can still mis-join uncommon compounds; `raw_text` is preserved.
- No OCR or table structure parsing yet.
- Exact pgvector cosine scan is used; ANN indexes (HNSW / IVFFlat) are deferred until Phase 8 benchmarking.
