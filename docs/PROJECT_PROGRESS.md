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
- **Milestone 7.1 — RAG generation reliability, privacy & citation validation — complete & live-verified:**
  - Added typed `AnswerStatus` (`ANSWERED`, `INSUFFICIENT_EVIDENCE`, `INVALID_OUTPUT`, `LLM_ERROR`) plus `truncated`, `validation_reason`, and `error` on `RAGAnswer`.
  - Fail-closed validation rejects empty/whitespace replies, truncated outputs (`done=False` or `done_reason="length"`), uncited substantive answers, unknown citation tags (alone or mixed with valid tags), and mixed abstention+claim outputs.
  - Replaced loose substring abstention matching with deterministic `classify_abstention()` (`"exact"`, `"mixed"`, `"none"`).
  - Hardened `OllamaClient` to local-only loopback endpoints by default (`127.0.0.1`, `localhost`, `::1`), rejecting remote/deceptive/malformed URLs, blocking HTTP redirects, bypassing proxies in local-only mode, and mapping HTTP 404 to an actionable `ollama pull` hint. Explicit opt-in via `allow_remote=True` / `--allow-remote` / `OLLAMA_ALLOW_REMOTE=1`.
  - Added mandatory generation-boundary tenant verification (`_validate_retrieved_tenants()`) in `answer_from_results()` so unauthorized or mixed-tenant chunks raise `TenantIsolationError` before context construction or LLM invocation.
  - Hardened `build_context_and_citations()` with XML `<source>` delimiters, duplicate `chunk_id` skipping, empty-chunk skipping, and closing-tag neutralization.
  - Added isolated live E2E test `test_live_pgvector_to_ollama_rag_pipeline` (PDF → embeddings → pgvector temp schema → tenant-scoped retrieval → Ollama → citation validation).
  - **Verified test results (deduplicated, 78 unique tests):**
    - Unit (`-m "not integration and not postgres and not ollama"`): **68 passed in 0.79s**
    - Offline embedding (`-m integration`): **2 passed in 15.88s**
    - PostgreSQL-only (`-m "postgres and not ollama"`): **6 passed in 12.85s**
    - Ollama + pgvector→Ollama E2E (`-m ollama`, `OLLAMA_CPU=1`): **2 passed in 56.19s**
  - **Re-run 7-query demo (`tenant='m61-verify'`, `llama3:latest`, `--cpu`, `top_k=2`):**
    - 5/6 answerable correctly answered with valid `[S1]` citation references (`10 days`, `30 days`, `Finance head`, `15 minutes`, `5 working days`).
    - 1/1 unsupported correctly abstained (maternity leave).
    - 1/6 incorrect abstention preserved as baseline (vacation days vs. annual leave).
    - 0 invalid model outputs, 0 unknown citations, 0 infrastructure errors.
    - Retrieval: `21.2–38.4 ms` warm (`12238.2 ms` first call incl. model/DB init). Generation: `3.1–11.9 s` on CPU.
  - **This completes Phase 1 with hardened local RAG reliability.**

## Completed Phase 2 (Milestones 8–14 — verified on Windows 11, Python 3.13.9)
- **Milestone 8 — Unified document loading architecture:** Added `DocumentLoaderRegistry`, `LoadedDocument`, `SourceUnit`, `SourceLocation`, `TableRecord`, `PDFLoader`, and migration `004_milestone_8_unified_sources` (`file_format`, `source_unit_type`, `source_location`, `section_title`, `extraction_method`). Addressed Phase 1 technical debt: XML attribute escaping in `prompts.py`, non-PDF `location="..."` rendering, and rejection of citation-only replies (`[S1]`).
- **Milestone 9 — DOCX and TXT ingestion:** Added `TXTLoader` (UTF-8 / UTF-8-BOM strict decoding, line-range tracking) and `DOCXLoader` (`python-docx==1.2.0`, ZIP decompression bomb guard, true document-order traversal of headings, paragraphs, lists, and tables). Verified live DOCX + TXT ingestion and retrieval in PostgreSQL.
- **Milestone 10 — Local OCR for scanned documents:** Installed local Tesseract OCR (`5.4.0`), `pytesseract==0.3.13`, and `Pillow==13.0.0`. Added `ocr.py` (`OCRConfig`, `ImageOCRLoader`, blank-page detection, configurable grayscale/contrast/EXIF preprocessing, CER/WER metrics) and page-level OCR fallback in `PDFLoader`. Measured **CER=0.0, WER=0.0** on clean synthetic scanned PDFs and PNGs (`803–1187 ms/doc`).
- **Milestone 11 — Structured table extraction:** Added `table_extractor.py` for PDF (`find_tables()` with empty-column filtering and bounding-box exclusion to prevent duplicate text) and DOCX tables, header-aware row serialization, and row-boundary oversized table splitting. Verified row-column retrieval accuracy (`test_table_retrieval_preserves_row_column_association`).
- **Milestone 12 — Token-aware chunking:** Added `chunkers.py` (`ChunkerConfig`, `split_text_by_tokens`) using the actual `all-MiniLM-L6-v2` tokenizer (256-token max), binary-search bisection for oversized unbroken words, and migration `005_milestone_12_chunking_config` for configuration-aware deduplication.
- **Milestone 13 — Recursive and semantic chunking:** Implemented hierarchical recursive splitting and batched sentence-embedding semantic breakpoint chunking in `chunkers.py` under the unified `chunk_pages_with_strategy()` interface (`fixed`, `token`, `recursive`, `semantic`).
- **Milestone 14 — Batch ingestion and comparative benchmarking:** Added `batch_service.py` (`ingest_directory`) and `benchmark.py` with a 20-document mixed-format evaluation corpus (`data/eval_phase2/`) and 30 questions (8 tuning, 22 eval).
  - **Measured chunking benchmark (19 answerable eval queries, `all-MiniLM-L6-v2`, `top_k=5`):**
    - `fixed` (800c / 150 overlap): 30 chunks, Recall@1=0.8947, Recall@3=0.9474, MRR@5=0.9211, 1.75 ms chunking
    - `token` (180 tok / 24 overlap): 30 chunks, Recall@1=0.8947, Recall@3=0.9474, MRR@5=0.9211, 7.55 ms chunking
    - `recursive` (180 tok): 30 chunks, Recall@1=0.8947, Recall@3=0.9474, MRR@5=0.9211, 14.94 ms chunking
    - `semantic` (180 tok, 25th pct): 37 chunks, Recall@1=0.8947, Recall@3=0.8947, MRR@5=0.9079, 843.36 ms chunking
  - **Recommended default:** `token` (or `recursive` for long multi-section docs) — matches `fixed` accuracy while guaranteeing zero token-limit violations without semantic chunking's ~50–100x chunking latency overhead.
  - **Phase 2 Test Suite (103 unique tests, all passing):** 86 unit, 4 embedding, 1 OCR, 10 PostgreSQL, 2 Ollama/E2E.

## Completed Phase 2.1 (Reliability, Citation Accuracy & Benchmark Integrity)
- **Task 1 — Physical PDF page citations:** Separated logical `unit_index` (`page_number` in `document_pages`/`chunks` for collision-free FK) from `physical_page_number` across `SourceUnit`, `PageRecord`, `Chunk`, `EmbeddedChunk`, `SearchResult`, `Citation`, `PgVectorStore`, `prompts.py`, and `rag_pipeline.py`. PDF tables on page 1 now cite `page="1" location="page 1, table 1"` instead of `page="2"`.
- **Tasks 2–3 — Repaired corpus (`data/eval_phase2_v2/`) & two-level benchmark (`docs/phase2_1_benchmark_results.json`):** Replaced raw `insert_text()` with wrapped auto-paginating `insert_textbox()`, added `validate_eval_dataset()` (26/26 answerable questions verified), and separated Document-level (`doc_hit_at_K`, `doc_mrr_at_5`) from Evidence-level (`evidence_hit_at_K`, `evidence_mrr_at_5`).
  - **Corrected benchmark (19 answerable eval queries, `all-MiniLM-L6-v2`):**
    - `fixed` / `token` / `recursive`: Doc Hit@1=`0.9474`, Doc Hit@3=`1.0`, Evidence Hit@1=`0.9474`, Evidence Hit@3=`1.0`, Evidence MRR@5=`0.9649` (chunking: `1.13` / `8.48` / `19.28` ms).
    - `semantic`: Doc Hit@1=`0.9474`, Doc Hit@3=`1.0`, **but Evidence Hit@1=`0.8947`, Evidence Hit@3=`0.9474`, Evidence MRR@5=`0.9228`** (chunking: `633.18` ms).
- **Tasks 4–6 — Extraction-aware dedup, retrieval profile isolation & CLI:** Added migration `006_phase_2_1_integrity` (`extraction_config_hash`, `retrieval_profile`, `extraction_status`, `physical_page_number`, partial unique index `WHERE extraction_status = 'complete'`). Connected `ingest_file()` / `ingest_directory()` to `pgvector_store` CLI with `--chunking-strategy`, `--retrieval-profile`, `--no-ocr`, `--no-tables`.
- **Tasks 7–10 — Token limits, tables, OCR safety, Ollama validation:** Enforced `max_tokens <= embedder.max_seq_length`, added single-row table splitting with original row numbers and 50%-area overlap filtering, pre-render PDF pixel budget checks, and Ollama port/UTF-8/`done` validation.
- **Phase 2.1 Test Suite (111 unique tests, all passing):** 93 unit (`4.88s`), 4 embedding (`21.36s`), 1 OCR (`6.26s`), 11 PostgreSQL (`25.02s`), 2 Ollama/E2E (`70.53s`).

## Completed Phase 3 (Advanced Hybrid Retrieval & Reranking — Milestones 1–7)
- **Milestone 1 — Preliminary fixes:** Row-level table evidence matching (`benchmark.py`), `retrieval_profile` config consistency & incomplete-extraction exclusion (`pgvector_store.py`), and unified ingestion/profile CLI (`rag_pipeline.py`).
- **Milestone 2 — BM25 sparse retrieval:** `bm25_search.py` (`rank-bm25==0.2.2`) with `BM25IndexManager` caching per `(tenant_id, retrieval_profile)`, compound identifier tokenization (`FIDO2`, `SEV-1`), and lifecycle hooks (`upsert_chunks`, `remove_document`, `invalidate`, `delete_document`).
- **Milestones 3–5 — Standardized retrieval, RRF & Cross-Encoder:** Extended `SearchResult` with per-stage scores/ranks; implemented `reciprocal_rank_fusion(k=60)` (`fusion.py`), `CrossEncoderReranker` (`reranker.py`, `cross-encoder/ms-marco-MiniLM-L-6-v2` `rev=c5ee24cb16019beea0893ab7796b1df96625c6b8`) with RRF fallback, `HybridRetriever` (`dense`, `bm25`, `hybrid`, `hybrid_rerank`), and thin `LangChainRetrieverAdapter` (`hybrid_retriever.py`).
- **Milestone 6 — End-to-end RAG integration:** Wired `HybridRetriever` + `RetrievalDiagnostics` into `run_pgvector_rag()` and CLI (`--retrieval-mode`, `--rrf-k`, `--diagnostics`).
- **Milestone 7 — Retrieval ablation & scalability (`docs/phase3_benchmark_results.json`):**
  - **Phase 2.1 Regression (19 eval queries):** `dense` Evidence Hit@1=`0.9474` / MRR@5=`0.9649` (`18.73 ms`); `bm25` `1.0000` / `1.0000` (`0.18 ms`); `hybrid` `0.9474` / `0.9737` (`17.41 ms`); `hybrid_rerank` `1.0000` / `1.0000` (`340.36 ms`, rerank `322.78 ms`).
  - **Phase 3 Challenge (7 answerable + 1 unsupported):** All 4 modes achieved `1.0000` Doc/Evidence Hit@1 & MRR@5; `hybrid_rerank` scored the unsupported query `-9.2925`.
  - **BM25 Scalability (100–2,000 synthetic chunks):** Build `1.68–34.72 ms`, mean query `0.257–5.148 ms`.
- **Phase 3 Test Suite (119 unique tests, all passing):** 98 unit (`2.53s`), 4 embedding (`11.91s`), 1 OCR (`4.46s`), 1 reranker (`15.17s`), 13 PostgreSQL, 2 Ollama/E2E.

## Completed Phase 3.1 (Hybrid Retrieval Reliability, Correctness & Security Hardening)
- **Milestone 1 — Transactional BM25 cache invalidation:** Added migration `007_phase_3_1_corpus_revisions` (`corpus_revisions` table + triggers on `documents` and `chunks`), `PgVectorStore.get_corpus_revision()`, and `load_bm25_snapshot()` (`REPEATABLE READ`). `BM25IndexManager` validates cached snapshots against committed DB revisions, never overwrites newer revisions with slow stale builds, and reflects cross-connection mutations/deletions/status changes automatically.
- **Milestone 2 — Retriever & cross-encoder model reuse:** `HybridRetriever` lazily constructs and reuses one `CrossEncoderReranker` (thread-safe double-checked locking) only when `hybrid_rerank` has fused candidates; `CrossEncoderReranker.load()` is thread-safe (`_load_lock`); `rag_pipeline.py` CLI reuses one `HybridRetriever` across all demo queries; `with_store()` allows replacing DB connections without losing cached models or BM25 manager.
- **Milestone 3 — Consistent sparse & dense scope:** Added shared corpus eligibility checks (`_assert_profile_consistent()` with optional `model_name`/`model_revision`) to `load_bm25_chunks()` / `load_bm25_snapshot()`. Expanded BM25 cache key to `(tenant_id, retrieval_profile, include_incomplete, model_name, model_revision, strict_profile)` and added `retrieval_profile` verification at the generation boundary.
- **Milestone 4 — Hardened Reciprocal Rank Fusion:** Deduplicates repeated `chunk_id` entries within each individual ranked list (keeping best valid rank), validates integer ranks >= 1 and finite scores, and rejects conflicting `tenant_id`, `document_id`, `document_version`, or `retrieval_profile` metadata.
- **Milestone 5 — Cross-encoder & BM25 edge cases:** Validates reranker output shape/count/finiteness, tracks `truncated_pairs` against `max_length=512`, reports `init_ms`/`cache_hit`/`corpus_revision`/counts in `RetrievalDiagnostics` (including dense-only mode), upgrades `tokenize_bm25()` to Unicode + compound identifiers, and guards against tokenless corpora (`BM25Okapi` div-by-zero).
- **Milestone 6 — Regression benchmark & lifecycle measurements (`docs/phase3_1_benchmark_results.json`):**
  - Phase 2.1 ablation (19 eval queries): `dense` Hit@1=`0.9474`/MRR@5=`0.9649` (`39.49 ms`); `bm25` `1.0000`/`1.0000` (`4.36 ms`); `hybrid` `0.9474`/`0.9737` (`41.35 ms`); `hybrid_rerank` `1.0000`/`1.0000` (`602.64 ms`).
  - Lifecycle experiment: cold BM25 build `18.30 ms`, warm BM25 retrieval `2.182 ms` (revision check `1.883 ms`), rebuild after ingest `17.03 ms`, rebuild after delete `14.79 ms`, reranker `load_count=1` across 5 sequential queries (cold init `481.61 ms`, warm rerank stage `68.11 ms`).
- **Phase 3.1 Test Suite (137 unique tests, all passing):** full pytest run `136 passed` + updated `test_live_legacy_milestone_6_migration_and_provenance` (`1 passed in 3.93s`).

## Completed Phase 4 (Stateful Agentic RAG with LangChain & LangGraph — Milestones 1–10)
- **Milestone 1 — Integration hardening:** Added credential-free `PgVectorStore.get_corpus_namespace()` (SHA-256 of host/port/db/schema) to `BM25CacheKey`, and added shared fail-closed `validate_candidate_scope()` (`backend/app/retrieval/scope.py`) enforced before fusion, reranking, grading, accumulation, and generation.
- **Milestone 2 — Genuine LangChain integration (`langchain-core==1.9.8`):** Added `EnterpriseLangChainRetriever` (`BaseRetriever` returning lossless `Document` objects) in `backend/app/retrieval/langchain_adapter.py`, and `LocalOllamaChatModel` (`BaseChatModel` preserving loopback-only transport, redirect/proxy blocks, timeout, and truncation metadata) + `invoke_structured_prompt()` in `backend/app/generation/langchain_ollama.py`.
- **Milestones 3–8 — LangGraph `StateGraph` (`langgraph==1.3.6`, `backend/app/agentic/`):** Modular 11-node stateful graph (`analyze_query`, `rewrite_query`, `route_retrieval`, `retrieve_evidence`, `conditional_rerank`, `grade_evidence`, `check_sufficiency`, `plan_corrective_retrieval`, `generate_answer`, `validate_answer`, `finalize`) with typed `AgenticRAGState`, bounded execution budgets, heuristic/fixed/LLM-adaptive routing, deterministic + LLM rewriting & decomposition, rank-based multi-query RRF accumulation, corpus revision reset across retries, batched grading & sufficiency checks, deterministic + optional LLM grounding validation, tenant-scoped `InMemorySaver` checkpointing (`{tenant}:{profile}:{thread_id}`), structured traces, and CLI (`python -m app.agentic.service`).
- **Milestone 9 — Phase 4 challenge corpus & benchmark (`docs/phase4_benchmark_results.json`, `docs/phase4_query_results.json`):** 12 synthetic docs, 8 tuning / 24 held-out eval questions (exact IDs, vocab mismatch, paraphrases, multi-doc, comparison, version conflict, hard negatives, follow-up, unsupported, prompt injection).
  - `A_dense_baseline`: Hit@5=`1.0000`, MRR@5=`0.9773`, mean `34.96 ms`, rerank `0%`.
  - `B_hybrid_rerank_baseline`: Hit@5=`1.0000`, MRR@5=`1.0000`, mean `503.47 ms`, rerank `100%`.
  - `C_adaptive_no_retry`: Hit@5=`1.0000`, MRR@5=`0.9545`, mean `158.45 ms`, 2/2 abstentions, rerank `75%`.
  - `D_full_agentic_heuristic`: Hit@5=`1.0000`, MRR@5=`0.9773`, mean `304.37 ms`, avg attempts `1.25`, 2/2 abstentions, rerank `75%`.
- **Phase 4 Test Suite (145 unique tests, all passing):** full run `141 passed, 4 failed` (test caller updates for new `corpus_namespace` key, disjoint tokens, and `Citation` kwargs) + 4/4 re-run passing; includes live E2E PostgreSQL → LangGraph → Ollama test (`test_live_e2e_postgres_langgraph_ollama_agentic_rag`).

## Completed Phase 4.1 (Agentic RAG Correctness, Grounding Reliability & Evaluation Integrity)
- **Milestone 1 — Actual execution evidence & source-bound scoring:** Extended `AgenticRAGState` / `AgenticRAGResult` with `retrieval_rounds`, `reranked_evidence`, `generation_context_evidence`, and `cited_chunk_ids`. Replaced reconstruction retrieval in benchmark with actual agent execution evidence and source-bound `SourceBoundRequirement` matching.
- **Milestone 2 — Fail-closed semantic grounding validation:** Added `VerificationStatus` (`VERIFIED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE`, `UNVERIFIED`, `VERIFICATION_ERROR`, `DISABLED`) and claim-level `ClaimVerificationItem`. `deterministic_validate_answer()` validates syntax/provenance only and never claims semantic grounding. Failed/malformed/budget-exhausted mandatory verification fails closed to `UNVERIFIED`.
- **Milestone 3 — Evidence sufficiency grading:** Added `has_answer_bearing_signal()` so topical overlap alone (or "no specific entitlement is listed") never yields `sufficient`. Decoupled `enable_llm_evidence_grading` from `routing_policy`.
- **Milestone 4 — Multi-doc coverage & rewriting:** Added stable `QueryRequirement` records, `recompute_coverage_from_evidence()` after pruning/reranking/context truncation, `_select_diverse_evidence()`, rewrite execution priority, `_preserve_critical_tokens()`, and differentiated post-validation recovery routes.
- **Milestone 5 — Corpus revisions, budgets & checkpoints:** Added `corpus_revision` lookup to dense-only retrieval, enforced `max_corpus_revision_retries`, fixed `max_model_calls` off-by-one (reserving budget for grounding & counting failed calls), tightened per-call Ollama timeouts to remaining deadline, and switched to SHA-256 collision-safe checkpoint keys with per-execution working-state isolation and thread locks.
- **Milestones 6–7 — Real local Ollama 4-way benchmark (`docs/phase4_1_benchmark_results.json`, `docs/phase4_1_query_results.json`):** Predefined 8-question held-out subset on `data/eval_phase4`, real `llama3:latest` CPU (`OLLAMA_CPU=1`), zero reconstruction retrieval:
  - `A_dense_rag`: Ret Hit `1.0000`, Gen-Ctx Hit `1.0000`, Fact Correctness `1.0000`, Abstentions `1/1` (`0/7` incorrect), Verification `DISABLED`, Mean `22.00 s` (`1.00` call).
  - `B_hybrid_rerank_rag`: Ret Hit `1.0000`, Gen-Ctx Hit `1.0000`, Fact Correctness `1.0000`, Abstentions `1/1` (`0/7` incorrect), Verification `DISABLED`, Mean `15.15 s` (`1.00` call).
  - `C_adaptive_no_retry`: Ret Hit `1.0000`, Gen-Ctx Hit `0.8571`, Fact Correctness `0.7143`, Abstentions `1/1` (`1/7` incorrect), Verified `6`, Attack `0`, Mean `27.79 s` (`1.50` calls).
  - `D_full_agentic`: Ret Hit `1.0000`, Gen-Ctx Hit `0.8571`, Fact Correctness `0.8571`, Abstentions `1/1` (`0/7` incorrect), Verified `6`, Attack `0`, Mean `86.65 s` (`2.75` calls).
- **Phase 4.1 Test Suite (152 unique tests, all passing):** `152 passed in 216.32s` (`0` failed, `0` skipped), including `test_live_e2e_phase4_1_with_real_llm_grounding_enabled`.

## Completed Phase 5 (RAGAS Evaluation, Automated Regression Testing & Empirical Optimization)
- **Milestone 1 — Targeted Phase 4.1 fixes:** Enforced `PARTIAL_ANSWER` when `subquestions_covered=False`, rejected empty/uncited `claim_checks`, rejected standalone years and category mismatches in `has_answer_bearing_signal()`, exposed `RAGAnswer.generation_context`, added thread-safe per-call `timeout_seconds` on `OllamaClient.chat()`, and revalidated `corpus_revision` before generation.
- **Milestone 2 — Genuine RAGAS (`ragas==0.4.4`):** Added `backend/app/evaluation/ragas_evaluator.py` wrapping local `LocalOllamaChatModel` + offline `LocalEmbedder` with zero hosted API fallbacks.
- **Milestones 3–5 — Versioned dataset, runner & failure taxonomy:** Built `data/eval_phase5/` (14 synthetic docs, 42 questions: 12 tuning / 30 held-out eval, SHA-256 manifest), `backend/app/evaluation/{config,dataset,records,deterministic_metrics,runner,regression}.py`, and structured `FailureCategory` tracking.
- **Milestones 6–7 — Tier 1 retrieval (30 eval) + Tier 2/3 real Ollama & local RAGAS (`n=6`):**
  - Tier 1 (`28` answerable): `dense` MRR@5=`0.9286` (`18.20 ms`) → `bm25` `0.9357` (`3.60 ms`) → `hybrid` `0.9464` (`23.04 ms`) → `hybrid_rerank` **`0.9821`** (`270.32 ms`); all modes `1.0000` recall@5.
  - Tier 2/3 `B_hybrid_rerank_rag`: Fact=`1.0000`, Abst=`1/1` (`0/5` incorrect), RAGAS `faithfulness=1.0000` (5/6), `context_recall=1.0000` (5/6), mean `27.81 s`.
  - Tier 2/3 `D_full_agentic`: Fact=`0.7000` (`0.6000` full), Gen-Ctx Hit=`0.8000` (`1` lost before gen), Abst=`1/1` (`1/5` incorrect), Verified=`4`, RAGAS `faithfulness=1.0000` (4/6), `context_recall=1.0000` (4/6), mean `28.11 s`.
- **Milestone 8 — Regression gates & CI:** Saved `docs/phase5_regression_baseline.json` + `.github/workflows/ci-eval.yml` (fast PR unit/schema checks + self-hosted manual real-model RAGAS gate).
- **Phase 5 Test Suite (161 unique tests, all passing):** full run `160 passed, 1 failed` (mock `_open` kwarg compat fix in `ollama_client.py`) + re-run `1 passed in 0.92s`; includes live local `ragas==0.4.4` `Faithfulness` test.

## Completed Phase 5.1 (Evaluation Hardening, RAGAS Corrections & CI/CD Regression Validation)
- **Milestones 1–2 — Regression checker & baseline integrity:** Normalized both `phase5.1-v1` and legacy Phase 5 `tier2_3_e2e_ragas` artifacts in `regression.py` (`--config`, `--report-out`, exit codes `0`/`1`/`2`), added RAGAS `coverage_rate` gating, identity comparability checks, hardware-aware latency handling, and explicit atomic promotion CLI (`backend/app/evaluation/baseline.py`). Verified `PASS (exit=0)` against real Phase 5 artifacts.
- **Milestones 3–5 — 4-metric RAGAS, denominators & context accounting:** Enabled all 4 configurable genuine metrics (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`), decoupled retrieval metrics from generation abstentions, preserved valid `0.0` scores, and distinguished `generation_context=None` vs `()`.
- **Milestones 6–8 — Atomic resumability, CI & failure analysis:** Implemented SHA-256 fingerprinted atomic checkpoints (`--resume`, `--output-dir`, `--retry-failed`), updated `.github/workflows/ci-eval.yml` to generate fresh candidates on trusted `workflow_dispatch`, and fixed `e08` plural mismatch via `_light_stem()` in `validation.py`.
- **Live 4-metric RAGAS smoke benchmark (`docs/phase5_1_candidate/benchmark_results.json`, `e01,e17,e28`, `llama3:latest`):**
  - `faithfulness`: **`1.0000`** (`2/2` applicable, `1` unsupported inapplicable, `0` errors)
  - `answer_relevancy`: **`0.7758`** (`2/2` applicable, `1` unsupported inapplicable, `0` errors)
  - `context_precision`: **`1.0000`** (`2/2` applicable, `1` unsupported inapplicable, `0` errors)
  - `context_recall`: **`1.0000`** (`2/2` applicable, `1` unsupported inapplicable, `0` errors)

## Completed Phase 6 (Enterprise Authentication, RBAC, Document ACLs & PostgreSQL RLS)
- **Milestone 0 — Final Phase 5.1 regression fixes:** Enforced complete identity metadata, schema compatibility, `[0.0, 1.0]` range validation, internal RAGAS denominator consistency, `expected_fact_coverage` regression checks, and fresh run-specific candidate dirs in `.github/workflows/ci-eval.yml`.
- **Milestones 1–2 — Architecture, threat model & auth (`PyJWT==2.15.1`, `bcrypt==5.1.0`, `cryptography==51.0.1`):** Created `docs/SECURITY_ARCHITECTURE.md`, `docs/THREAT_MODEL.md`, `docs/AUTHENTICATION_SETUP.md`, `LocalJWTAuthProvider` (HS256, disabled by default), and `EntraIDAuthProvider` (RS256, mocked JWKS, trusted `tid`, ID-token rejection).
- **Milestones 3–6 — Security schema, RBAC, ACLs & PostgreSQL RLS (`008_phase_6_security_and_rls`):** Added `tenants`, `users`, `external_identities`, `tenant_memberships`, `roles`, `permissions`, `role_permissions`, `membership_roles`, `groups`, `group_memberships`, `document_acls` (default-restricted, deny precedence), `security_audit_events`, `app_doc_read_allowed()`, RLS policies on `documents`/`document_pages`/`chunks`/`document_acls`/`security_audit_events`, and restricted `rag_runtime` role (`NOBYPASSRLS`, append-only audit). Applied non-destructively to dev DB.
- **Milestones 7–12 — Permission-aware RAG, secrets & audit:** Implemented `SecureHybridRetriever` (ACL-filtered SQL + RLS + ACL-fingerprinted BM25 cache), `SecureRAGService` (thread ownership + pre-gen ACL revalidation), `SecureDocumentService`, `SecretProvider` (`EnvSecretProvider` + optional `AzureKeyVaultSecretProvider`), and redacting `AuditLogger`.
- **Milestones 13–15 — Adversarial, RLS & live E2E security verification:** `test_phase6_security.py` **5/5 passed in 74.50s** (real `rag_runtime` RLS, reranker spy, ACL revocation, append-only audit, and live Ollama HR-vs-employee demo).

## Completed Phase 6.1 (Critical Security Corrections & Secure LangGraph Integration)
- **Corrective Migrations (`009_phase_6_1_security_hardening`, `010_phase_6_1_external_identities_pk`):** Pre-migration `pg_dump` backup (`rag_db_pre_009.dump`, 68,983 bytes) verified; replaced all permissive `FOR ALL` RLS policies with 18 explicit operation-specific policies; added `app_has_permission()` + DB-backed group/active-identity checks inside `app_doc_read_allowed()`; revoked `SELECT` on `users.password_hash` from `rag_runtime`; transactionally replaced `external_identities` PK with `(provider, external_tenant_id, external_subject)`. Preserved all 9 docs, 18 pages, 18 chunks, 18 embeddings, and 0 ACLs.
- **Restricted Runtime DB & Versioned ACLs:** Added `get_app_database_url(strict=True)`, `verify_restricted_runtime_connection()`, `provision_runtime_login()` (`psycopg.sql`), `refresh_security_context()`, `resolve_authorized_document_versions()` (wrapped in `rls_transaction`), tenant-consistent ACL principal checks, `set_document_acl_authorized()`, and `read_audit_events()` (`audit:read`). Filtered both dense and BM25 SQL by exact `(document_id, document_version)` and updated `get_document_metadata()` to return only the highest authorized version.
- **Genuine Secure LangGraph Integration:** Added `SecureAgenticRetrieverAdapter` (request-scoped `ContextVar`, no JWTs in graph state/checkpoints) and `SecureAgenticRAGService` wrapping the real Phase 4.1 LangGraph `StateGraph` with thread ownership, stale-history sanitization on ACL revocation, and post-generation/pre-emission ACL revalidation.
- **Entra ID & CI Baseline:** Added JWKS key-rotation refresh-on-miss and optional `expected_scopes`/`expected_roles`; pointed `.github/workflows/ci-eval.yml` real-model gate to `docs/phase5_1_approved_baseline.json` (fails closed with exit code 2 until explicitly promoted).
- **Phase 6.1 Verification:** `test_phase6_1_security.py` **5/5 PASSED** including independent restricted `LOGIN` role direct-table RLS checks, reranker/LLM spies, prompt-injection immunity, revocation/checkpoint sanitization, and live local Ollama secure LangGraph E2E demo. See `docs/PHASE6_1_CHECKPOINT.md`.

## Completed Phase 7 (Production FastAPI Backend, React Frontend & End-to-End Application)
- **Milestone 0 — Security Integration Gate:** Injected `candidate_authorizer` into LangGraph `AgenticNodes` (`conditional_rerank`, `grade_evidence`, `generate_answer`, pre-verification `validate_answer`); deferred conversation history commits until post-authorization (`commit_history=False` + `commit_conversation_turn()`); tracked ALL generation-context influencing resources; enforced strict `APP_DATABASE_URL` + `verify_restricted_runtime_connection()` on FastAPI startup and per-request connections.
- **Migration `011_phase_7_conversations_and_jobs`:** Added `conversations`, `conversation_messages`, `message_citations`, `message_evidence_resources`, and `ingestion_jobs` with RLS and `rag_runtime` grants (verified on isolated schemas; ready for dev `public` apply).
- **FastAPI Backend (`fastapi==0.170.9`, `uvicorn==0.58.0`, `python-multipart==0.0.37`):** Built `backend/app/main.py`, `core/{config,bootstrap}.py`, `api/{dependencies,schemas}.py`, and `/api/v1` routers for `auth`, `chat`, `conversations`, `documents`, `admin`, `evaluations`, `audit`, and `health`.
- **React + TypeScript + Vite Frontend (`frontend/`):** Built React 19 + TS 5.8 + Vite 6.4 enterprise app with in-memory Bearer auth, workspace switcher, dark/light theme, safe JSX rendering, and 8 views (`LoginPage`, `ChatPage`, `ConversationsPage`, `DocumentsPage`, `EvaluationsPage`, `UsersPage`, `PermissionsPage`, `AuditPage`). `npm run typecheck` and `npm run build` passed (`0` vulnerabilities, `296.38 kB` bundle).
- **Phase 7 Verification:** `test_phase7_api.py` **2/2 PASSED**. See `docs/PHASE7_CHECKPOINT.md`, `docs/API_REFERENCE.md`, and `docs/APPLICATION_SETUP.md`.

## Completed Phase 7.1 (Application Integration, Security Hardening & E2E Validation)
- **Migration `012_phase_7_1_application_security_hardening`:** Replaced tenant-only `FOR ALL` RLS on `message_citations`, `message_evidence_resources`, and `ingestion_jobs` with explicit operation-specific parent-owner policies; added narrowly scoped `rag_auth` (credential check only, no document access) and `rag_admin` (RBAC/groups/ACLs only) roles; added safe `grant_initial_document_owner_acl()` (`SECURITY DEFINER`, refuses if any ACL row already exists).
- **Persistent Conversation Memory & Profiles:** Added `history_override` on `AgenticRAGService.ask()` and `SecureAgenticRAGService.ask()`; `POST /api/v1/chat/query` restores bounded authorized history from PostgreSQL while excluding revoked assistant answers; added `RAG_EXECUTION_PROFILE` (`fast_local` / `fully_verified`).
- **Evaluation Normalization & Frontend Polling:** Normalized real Phase 5 `tier1_retrieval_all_eval` fields and Phase 5.1 4-metric RAGAS summary with denominators + honest blocked baseline status in `evaluations.py` and `EvaluationsPage`; added continuous bounded job polling, `AbortController`, and workspace-switch cleanup.
- **Verification:** `test_phase7_1_security.py` **2/2 PASSED** (3 independent restricted LOGIN roles, HTTP upload, child-record RLS, history restoration, eval normalization); frontend `typecheck` & `build` **PASS** (`298.23 kB`). See `docs/PHASE7_1_CHECKPOINT.md`.

## Completed Phase 8 (Security Closure, Performance Engineering, Benchmarking & Production Readiness)
- **Milestone 0 — Security Closure (`013_phase_8_ownership_closure`):** Added `document_ingestion_claims` table + job-bound 4-arg `grant_initial_document_owner_acl(tenant, doc, ver, job_id)` (legacy 3-arg fails closed returning `FALSE`) preventing ACL-empty or post-revocation ownership claims. Propagated `inherited_resources` from prior authorized conversation turns into newly persisted `message_evidence_resources` in `chat.py` with final pre-persistence authorization check.
- **Benchmarking Suite (`backend/app/benchmarking/{metrics,corpus,runner}.py`):** Implemented IR metrics (`P@K`, `R@K`, `Hit@K`, `MRR`, `nDCG@K`), `psutil` resource snapshots, PostgreSQL DB/vector-index sizing, configurable deterministic synthetic enterprise corpus generator, isolated-schema ingestion/retrieval ablation runner (JSON + CSV), and concurrent retrieval load tester (`1/5/10` workers).
- **Measured Results (50 synthetic docs, 33 answerable queries, Windows 11 CPU):**
  - `bm25`: `R@5=1.0000`, `MRR@10=0.9242`, `nDCG@5=0.9441`, **`mean=4.75 ms`**
  - `dense`: `R@5=0.8485`, `MRR@10=0.6442`, `nDCG@5=0.6899`, `mean=30.53 ms`
  - `hybrid`: `R@5=0.9091`, `MRR@10=0.8461`, `nDCG@5=0.8459`, `mean=32.82 ms`
  - `hybrid_rerank`: `R@5=1.0000`, `MRR@10=0.9242`, `nDCG@5=0.9441`, `mean=175.37 ms`
  - Load test (`hybrid`, 20 req/level, unpooled DB conn): `c=1` `0.46 RPS` (`p50=56.41 ms`, `p95=111.96 ms`), `c=5` `2.16 RPS` (`p50=195.76 ms`), `c=10` `3.82 RPS` (`p50=454.89 ms`).
- **Verification:** `test_phase8_security_and_bench.py` **3/3 PASSED**. See `docs/PHASE8_CHECKPOINT.md` and `docs/PHASE8_BENCHMARK_REPORT.md`.

## Completed Phase 8.1 (Security Closure, Benchmark Correction & Final Validation)
- **Migration `014_phase_8_1_exact_job_ownership`:** Enforced exact `ingestion_jobs.document_id/version` binding inside `grant_initial_document_owner_acl()`; wrapped ingest + claim + job completion in a single atomic transaction in `documents.py` (`skipped` duplicates never claim ownership); moved conversation history loading/authz check inside `chat_semaphore` in `chat.py`.
- **Corrected 50-Doc Benchmark (`docs/phase8_1_bench/phase8_benchmark_results.json`):** PostgreSQL-verified counts (`50` docs, `150` pages, `150` embeddings, `0` failed, `52.75 s` incl. cold load / `~378 docs/min` warm); retrieval ablation `bm25` `MRR@10=0.9242` (`9.72 ms`), `dense` `0.6442` (`64.87 ms`), `hybrid` `0.8470` (`69.72 ms`), `hybrid_rerank` `0.9242` (`532.09 ms`). Original faulty `docs/phase8_bench/` artifact preserved unchanged.
- **Dashboard & Frontend:** Exposed `phase8_1_benchmark` in `evaluations.py` + `EvaluationsPage`; `typecheck` & `build` **PASS** (`299.74 kB`). See `docs/PHASE8_1_CHECKPOINT.md`.

## Completed Phase 9 (Final Security Closure, Dockerization, CI/CD & Local Production Readiness)
- **Migration `015_phase_9_trusted_doc_claims`:** Added `SECURITY DEFINER` `AFTER INSERT ON documents` trigger recording `(creator_user_id, created_tx = txid_current())` in `document_ingestion_claims`; `grant_initial_document_owner_acl()` now requires same-transaction creation (`created_tx = txid_current()`), closing the runtime `ingestion_jobs` forgery loophole.
- **Dockerization & Compose:** Added non-root `backend/Dockerfile`, multi-stage Nginx `frontend/Dockerfile` + `nginx.conf`, extended `docker-compose.yml` (`profiles: ["app"]`, preserving `pgdata`, host Ollama via `host.docker.internal:11434`), and `scripts/backup_postgres.ps1`.
- **CI/CD:** Extended `.github/workflows/ci-eval.yml` with `frontend-checks` and `docker-config-validate` on free GitHub-hosted runners. See `docs/PHASE9_CHECKPOINT.md` and `docs/LOCAL_DEPLOYMENT_GUIDE.md`.

## Completed Phase 9.1 (Final Deployment Verification & Engineering Closure)
- **Docker & Env Hardening:** Added root `.dockerignore` (2.49 MB backend build context), removed all fallback passwords/JWT secrets in `docker-compose.yml` (`:?`), reconciled host vs Docker vars in `.env.example`, updated CI `docker-config-validate`, and added `backend/app/core/prepare_models.py` for one-time `hf_cache` initialization.
- **Bootstrap, Backup & Health:** Extended `bootstrap.py` to provision all 3 restricted login roles (`rag_app_login`, `rag_auth_login`, `rag_admin_login`); hardened `scripts/backup_postgres.ps1` with explicit `$LASTEXITCODE` and non-empty file checks; updated `/health/ready` to return HTTP `503` when DB/runtime role is degraded and report `retrieval_ready` vs `inference_ready`. See `docs/PHASE9_1_CHECKPOINT.md` and `docs/LOCAL_DEPLOYMENT_GUIDE.md`.
- **Live local deployment verified:** Backup created & restore-tested (`backups/rag_db_20270101_144121.dump`), migrations `011`–`015` applied with all legacy records preserved (`documents=9`, `document_pages=18`, `chunks=18`, `document_acls=0`), all 3 restricted logins verified, offline `hf_cache` verified (`RAG_OFFLINE_MODELS=1`), `OLLAMA_ALLOW_REMOTE=1` added to `docker-compose.yml` (commit `5ed7949`), all 3 containers healthy, `/health/ready` reports `status="ready"` direct and via Nginx, and user personally verified upload, grounded answers, citations, follow-ups, and access isolation.

## Completed Phase 10 (Final Documentation, Portfolio Presentation, Knowledge Transfer & Interview Prep)
- Polished [README.md](../README.md) with architecture overview, verified benchmark results, setup/Docker instructions, and honest limitations.
- Created [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) (7 Mermaid diagrams derived directly from code, including the actual 11-node LangGraph `StateGraph` and PostgreSQL ER schema).
- Created [FINAL_BENCHMARK_REPORT.md](FINAL_BENCHMARK_REPORT.md), [DEMO_GUIDE.md](DEMO_GUIDE.md), [PROJECT_LEARNING_GUIDE.md](PROJECT_LEARNING_GUIDE.md), [CODEBASE_WALKTHROUGH.md](CODEBASE_WALKTHROUGH.md), [INTERVIEW_PREPARATION.md](INTERVIEW_PREPARATION.md), and [PHASE10_CHECKPOINT.md](PHASE10_CHECKPOINT.md).
- Updated [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) (ADRs 64–69).
- **Project status:** Final phase complete. No new features or cloud/paid services introduced.

## Optional Future Improvements (Not Mandatory Phases)
- Connection pooling (`psycopg_pool`), HNSW/IVFFlat pgvector ANN benchmarks on larger corpora, persistent LangGraph checkpointer, fresh 50-doc Agentic-vs-Conventional + independent-judge RAGAS evaluation, remote CI execution confirmation, and TLS/secrets hardening if ever deployed publicly.
