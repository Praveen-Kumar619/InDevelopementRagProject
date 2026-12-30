# Phase 3.1 Continuation Checkpoint

- **Current Phase:** Phase 3.1 — Hybrid Retrieval Reliability, Correctness & Security Hardening (COMPLETE)
- **Last Completed Milestone:** Milestone 7 (Documentation, Checkpoint & Phase 4 Readiness)
- **Current Status:** Ready for Phase 4 (LangGraph agentic orchestration — awaiting user approval)
- **Git Branch:** `phase-2-advanced-ingestion` (changes uncommitted, not pushed)

## Local Environment Sync Completed
- Installed missing dependencies from `backend/requirements.txt`: `python-docx==1.2.0`, `pytesseract==0.3.13`, `Pillow==13.0.0`, `rank-bm25==0.2.2`.
- Existing `.env` keys verified complete (`POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT`, `DATABASE_URL`, `TEST_DATABASE_URL`).
- Preserved existing PostgreSQL data (`9 documents, 18 pages, 18 chunks`).
- Applied pending migrations transactionally: `004_milestone_8_unified_sources`, `005_milestone_12_chunking_config`, `006_phase_2_1_integrity`, `007_phase_3_1_corpus_revisions`.
- Downloaded missing pinned reranker model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (`rev=c5ee24cb16019beea0893ab7796b1df96625c6b8`).
- Reused existing `sentence-transformers/all-MiniLM-L6-v2`, local Tesseract OCR (`C:\Program Files\Tesseract-OCR\tesseract.exe`), and local Ollama (`llama3:latest`).

## Phase 3.1 Changes Summary
- `backend/app/storage/schema.sql` & `backend/app/storage/migrations.py`: Added migration `007_phase_3_1_corpus_revisions` (`corpus_revisions` table + `AFTER INSERT OR UPDATE OR DELETE` triggers on `documents` and `chunks`).
- `backend/app/storage/pgvector_store.py`: Added `get_corpus_revision()`, `load_bm25_snapshot()` (`REPEATABLE READ`), and extended `_assert_profile_consistent()` to support standalone BM25 and hybrid corpus alignment.
- `backend/app/retrieval/bm25_search.py`: Full eligibility cache key `(tenant_id, retrieval_profile, include_incomplete, model_name, model_revision, strict_profile)`, DB revision validation with stale-build overwrite protection, `get_or_build_with_status()`, Unicode compound tokenizer, and tokenless-corpus guard.
- `backend/app/retrieval/fusion.py`: Per-method deduplication (best valid rank), strict rank/score validation, and conflicting metadata rejection.
- `backend/app/retrieval/reranker.py`: Thread-safe double-checked lazy `load()`, `load_count`/`last_init_ms`, strict output shape/count/finiteness validation, and `truncated_pairs` reporting.
- `backend/app/retrieval/hybrid_retriever.py`: Lazy single reranker reuse (`get_reranker()`), `with_store()` for safe connection replacement, aligned sparse/dense scope parameters, and full `RetrievalDiagnostics` (including dense-only mode).
- `backend/app/generation/rag_pipeline.py`: Generation-boundary `retrieval_profile` validation and shared `HybridRetriever` reuse across CLI queries.
- `backend/app/retrieval/benchmark_phase3_1.py` & `docs/phase3_1_benchmark_results.json`: Regression ablation + BM25/reranker lifecycle measurements.
- `backend/tests/test_phase3_1_hardening.py`: 18 new regression tests (unit + live PostgreSQL).
- `backend/tests/test_pgvector_store.py`: Updated legacy migration test to expect `007_phase_3_1_corpus_revisions`.

## Verified Test Results
- Previous reported count: 119 unique tests
- Current unique count: **137 unique tests** (137 passed, 0 failed, 0 skipped)
  - Full run: `136 passed, 1 failed in 151.84s` (old migration list assertion in `test_live_legacy_milestone_6_migration_and_provenance`)
  - Re-run after assertion update: `1 passed in 3.93s`

## Key Benchmark & Lifecycle Results (`docs/phase3_1_benchmark_results.json`)
- Phase 2.1 ablation (19 eval queries): `dense` Hit@1=`0.9474`/MRR@5=`0.9649` (`39.49 ms`), `bm25` `1.0000`/`1.0000` (`4.36 ms`), `hybrid` `0.9474`/`0.9737` (`41.35 ms`), `hybrid_rerank` `1.0000`/`1.0000` (`602.64 ms`).
- Lifecycle: cold BM25 build `18.30 ms`, warm BM25 retrieval `2.182 ms` (rev check `1.883 ms`), rebuild after ingest `17.03 ms`, rebuild after delete `14.79 ms`, reranker `load_count=1` across 5 queries (cold init `481.61 ms`, warm rerank stage `68.11 ms`).

## Interfaces Ready for Phase 4 (LangGraph)
- `HybridRetriever.retrieve(query, tenant_id=..., config=HybridRetrievalConfig(mode=...))` -> `dense`, `bm25`, `hybrid`, `hybrid_rerank` + `RetrievalDiagnostics`
- `CrossEncoderReranker.rerank(query, candidates, top_k=...)` -> `RerankOutput`
- `answer_from_results(...)` / `run_pgvector_rag(..., hybrid_retriever=...)` -> `RAGAnswer` with strict tenant/profile/citation validation
- `HybridRetriever.with_store(new_store)` -> safe DB connection swap without reloading models

## Known Limitations
- Application-enforced tenant scoping only (no auth/RBAC/PostgreSQL RLS yet — Phase 6).
- `LangChainRetrieverAdapter` returns dicts, not `langchain_core` `Document` objects (Phase 4).
- Small synthetic evaluation corpora; comprehensive multi-document evaluation deferred to Phases 4–5.
- Exact pgvector cosine scan (ANN indexes deferred to Phase 8).

## Next Step
Await explicit user approval before starting Phase 4 (LangGraph agentic orchestration).

