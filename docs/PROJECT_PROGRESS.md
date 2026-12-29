# Progress

## Completed (verified on Windows, Python 3.13.5, project `.venv`)
- **Milestone 1 — PDF extraction:** Page-level extraction via PyMuPDF with blank/missing/corrupted/password-protected handling. Added UUID4 `document_id`, SHA-256 `content_hash`, `document_version`, and `tenant_id` so documents sharing a filename never collide.
- **Milestone 2 — Text cleaning:** Unicode normalization, ligature/soft-hyphen/control-character cleanup, whitespace normalization. Improved line-break hyphen handling conservatively (`risk-based`, `long-term`, `multi-factor`, `HR-policy`) and preserved original extracted text in `raw_text`.
- **Milestone 3 — Chunking:** Baseline 20 tests verified with pytest on handover, then expanded with collision-free chunk IDs (`{document_id}:v{version}:p{page}:c{index}`) and non-empty `document_id` validation.
- **Milestone 4 — Local embedding generation:**
  - Installed CPU-only `torch==2.16.0+cpu` and `sentence-transformers==6.3.0` (with existing `numpy==2.5.5` from `pymupdf==2.3`).
  - Implemented `backend/app/embeddings/embedder.py` with `LocalEmbedder`, `EmbeddedChunk`, `EmbeddingError`, and `build_embedding_matrix`.
  - Integrated directly with `extract_pages`, `clean_pages`, and `chunk_pages`.
  - Added token count check and `truncated` flag/warning against the model's `max_seq_length` (256 tokens).
  - Executed `python -m app.embeddings.embedder ../data/sample_documents`:
    - Model: `sentence-transformers/all-MiniLM-L6-v2` (384 dims, max 256 tokens)
    - Documents: 3, Pages: 6, Chunks: 6, Embeddings: 6
    - Matrix shape: `(6, 384)`, dtype: `float32`, L2 norm: `1.000000`
    - Truncated chunks: 0 (`min=25`, `max=39` tokens)
    - Initial load + download time: `58.805s`; encoding time: `0.343s`
  - Test results: 33 unit tests passed (`pytest -m "not integration"`) + 1 real model integration test passed offline inside the sandbox (`pytest -m integration`).

- **Milestone 5 — Manual NumPy vector similarity search:**
  - Implemented `backend/app/retrieval/vector_search.py` with vectorized `cosine_similarities()`, `search_by_vector()`, `search_chunks()`, `evaluate_retrieval()`, and `format_result()`, decoupled from the embedding model.
  - Handles empty collections, invalid `top_k`, dimension mismatches, non-finite values, zero vectors (returning `0.0`), duplicates, and deterministic tie-breaking by `(-score, chunk_id)`.
  - Verified with 8 unit tests + 1 offline real-model integration test (`backend/tests/test_vector_search.py`).
  - Preliminary evaluation on 6 answerable demo queries (tiny synthetic corpus of 3 PDFs / 6 chunks, `all-MiniLM-L6-v2`):
    - `Recall@1`: `0.8333` (5/6 — *"How many vacation days do employees receive?"* ranked sick leave p2 `0.5513` slightly ahead of annual leave p1 `0.5301`)
    - `Recall@3`: `1.0000` (6/6)
    - `MRR`: `0.9167`
  - Out-of-scope probe (*"What is the company's maternity leave policy?"*): returned `hr_leave_policy.pdf` p1 at `0.4234`, only `0.0754` below the correct critical-incident top-1 score (`0.4988`), demonstrating why raw similarity thresholds are fragile.

- **Milestone 5.1 — Embedding & vector retrieval reliability fixes:**
  - **Model compatibility & metadata:** Added `model_revision`, `embedding_dimension`, and `normalized` metadata to `EmbeddedChunk` and `VectorIndex`. `search_index()` / `search_chunks()` raise `EmbeddingCompatibilityError` on mismatched model names, revisions, or dimensions (even when two models share the same dimension).
  - **Aligned immutable `VectorIndex`:** Matrix copy is marked read-only (`writeable=False`) and paired in lockstep with `chunks` and `chunk_ids`. Removed unsafe detached-matrix override from public search functions.
  - **Stronger embedding validation:** `embed_batch()` now enforces strict 2D output shape, exact row count, configured embedding dimension, finite values, and unit L2 norm (`atol=1e-3`) when normalization is enabled.
  - **Consistent token-limit enforcement:** Both document chunks and user queries count tokens (`add_special_tokens=True, truncation=False`) before encoding and raise `TokenLimitExceededError` with actionable guidance when exceeding `max_seq_length` (no silent truncation).
  - **Zero-vector handling:** `build_vector_index()` rejects zero-norm document vectors; `search_index()` rejects zero-norm query vectors. `cosine_similarities()` stays mathematically safe (`0.0`, no `NaN`).
  - **Metric naming & determinism:** Renamed truncated reciprocal rank from `MRR` to `MRR@{max_k}` (`MRR@3`), added `compute_ranking_metrics()` for deterministic unit testing, validated `ks`, and documented the single-relevant-page-per-query assumption for `Recall@K`.
  - **CLI & offline mode:** Added `--query`, `--interactive` (reuses loaded model and `VectorIndex`), and `--offline` (`local_files_only=True`). Replaced network-dependent negative unit test with a fast deterministic mocked failure test.
  - **Test results:** Baseline before edits `43 passed in 33.27s`. After edits: `49 passed in 1.19s` (unit tests, 0 failures) + `2 passed in 26.38s` (offline integration tests, 0 warnings).
  - **Readiness for Milestone 6:** Embedding metadata, compatibility validation, strict shape/norm checks, and non-zero/non-truncated enforcement are now in place before introducing PostgreSQL/pgvector.

- **Milestone 6 — Persistent vector storage (PostgreSQL + pgvector) — complete & live-verified:**
  - Installed `psycopg[binary]==3.3.11` and `pgvector==0.5.1` in `.venv`.
  - Added `docker-compose.yml` (`pgvector/pgvector:pg17`), `.env.example`, and `backend/app/storage/schema.sql` with `documents` and `chunks` tables, `(document_id, document_version)` primary/foreign keys, `(tenant_id, content_hash)` deduplication index, model/revision/norm metadata columns, and `vector(384)`.
  - Implemented `backend/app/storage/pgvector_store.py` (`PgVectorStore`, `DocumentMetadata`, `validate_chunk_for_storage()`, `compare_retrieval()`, CLI supporting `--init`, `--ingest`, `--compare`, `--query`, `--offline`).
  - Returns the same `SearchResult` dataclass as NumPy retrieval using exact cosine distance (`1 - (embedding <=> %s::vector)`) with deterministic tie-breaking by `chunk_id`.
  - Started `rag_pgvector` (`pgvector/pgvector:pg17`) via Docker Compose (healthy, schema auto-applied).
  - Verified live NumPy-vs-pgvector comparison (`--compare ../data/sample_documents --offline --top-k 3 --tenant-id demo-tenant`):
    - **7/7 exact rank matches** across all demo queries
    - **3/3 chunk ID overlap** on every query
    - **Max score diff:** `0.00000008` (range `0.00000002`–`0.00000008`, float32 precision)
  - Verified tests: **56 unit tests passed** (`3.88s`) + **1 live `@pytest.mark.postgres` integration test passed** (`54.28s`, 0 warnings).

## Planned (not yet implemented)
- Milestone 7: Basic local RAG generation with Ollama and citations.
- Phase 2+: Advanced ingestion, BM25/hybrid/RRF/reranking, LangChain, LangGraph, RBAC/multi-tenancy, RAGAS, FastAPI, React UI, Docker/CI.

## Known limitations
- Heuristic hyphen handling at line breaks can still mis-join uncommon compound words outside the conservative prefix list; `raw_text` is retained so cleaning is reversible.
- Cleaning removes the column spacing of tables.
- No OCR, so scanned pages give empty text.
- Tables and multi-column pages may come out in an odd order.
- Page numbers are positions in the file, which can differ from printed numbers.
- Character-based chunking (800 chars, 150 overlap) is not yet token-aware; chunks exceeding `all-MiniLM-L6-v2`'s 256-token limit are flagged/warned rather than automatically split.
- `all-MiniLM-L6-v2` is English-focused; multilingual or stronger enterprise embedding models should be benchmarked later.
- Local embeddings live in memory only (no vector database yet).
