# Phase 2.1 Continuation Checkpoint

- **Current Phase:** Phase 2.1 — Ingestion Reliability, Citation Accuracy & Benchmark Integrity (COMPLETE)
- **Branch:** `phase-2-advanced-ingestion`
- **Last Completed Milestone:** Phase 2.1 (Tasks 1–10)
- **Current Milestone:** Ready for Phase 3 (awaiting user approval)

## Completed Tasks
- Task 1: Physical PDF page citations (`physical_page_number` separated from logical `unit_index`).
- Tasks 2–3: Repaired wrapped/paginated corpus (`data/eval_phase2_v2/`), `validate_eval_dataset()`, and two-level Document + Evidence benchmark (`docs/phase2_1_benchmark_results.json`).
- Tasks 4–5: Extraction-aware deduplication (`compute_extraction_fingerprint`), `retrieval_profile` isolation, and migration `006_phase_2_1_integrity`.
- Task 6: Unified mixed-format CLI in `pgvector_store.py`.
- Tasks 7–10: `max_seq_length` enforcement in `chunkers.py`, single-row table splitting + 50% overlap filter in `table_extractor.py`, pre-render pixel budget + `extraction_status` in `document_loader.py`, and Ollama URL port / UTF-8 / `done` validation in `ollama_client.py`.
- All 111 unique tests passing (93 unit, 4 embedding, 1 OCR, 11 PostgreSQL, 2 Ollama/E2E).

## Exact Next Step
Await explicit user approval before starting Phase 3 (BM25 sparse retrieval, hybrid retrieval, RRF, and cross-encoder reranking).
