# Phase 8 Checkpoint — Security Closure, Performance Engineering, Benchmarking & Production Readiness

**Status:** COMPLETE (core milestones measured & verified on isolated schemas; live Azure deployment/Entra/Key Vault & interactive browser click-through remain `NOT EXECUTED`; migrations `011`–`013` verified on isolated schemas pending approval before applying to `public`)
**Branch:** `phase-2-advanced-ingestion`
**Date:** 2027-01-01

## 1. Completed Milestones
- **Milestone 0 — Security Closure (`013_phase_8_ownership_closure`):**
  - Added `document_ingestion_claims` table binding `(tenant_id, document_id, document_version)` to `creator_user_id` and `ingestion_job_id`.
  - Replaced `grant_initial_document_owner_acl(tenant, doc, ver)` (now fails closed returning `FALSE`) with job-bound 4-arg `grant_initial_document_owner_acl(tenant, doc, ver, job_id)` requiring an active `processing` job owned by the exact `(tenant_id, user_id)`, locking the document row (`FOR UPDATE`), rejecting pre-existing ACL rows, and recording an immutable claim (`ON CONFLICT DO NOTHING`) so revoked documents can never be re-claimed.
  - Propagated `inherited_resources` from prior authorized conversation messages into newly saved `message_evidence_resources` in `backend/app/api/routers/chat.py`, with a final pre-persistence authorization check.
- **Milestone 1–4 & 7 — Benchmarking & Load-Testing Suite (`backend/app/benchmarking/`):**
  - `metrics.py`: `precision_at_k`, `recall_at_k`, `hit_rate_at_k`, `reciprocal_rank`, `ndcg_at_k`, `percentile`, `capture_resource_snapshot()` (`psutil`), and `get_postgres_sizes()`.
  - `corpus.py`: deterministic configurable synthetic enterprise corpus generator (`--num-docs`, `--seed`).
  - `runner.py`: isolated-schema benchmark runner exporting JSON + CSV (`docs/phase8_bench/phase8_benchmark_results.json`, `docs/phase8_bench/phase8_retrieval_ablation.csv`). Fixed post-run `IngestResult` field names (`page_count`, `chunk_count`, `status="skipped"`) for future runs.

## 2. Measured Phase 8 Results (50 synthetic docs, 36 queries / 33 answerable, Windows 11 CPU)
- **Retrieval Ablation (warm, `top_k=10`, `all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-6-v2`):**
  - `bm25`: `P@3=0.3636`, `R@3=1.0000`, `R@5=1.0000`, `MRR@10=0.9242`, `nDCG@5=0.9441`, `cold=44.95 ms`, **`mean=4.75 ms`**, `p95=5.94 ms`
  - `dense`: `P@3=0.2727`, `R@3=0.8030`, `R@5=0.8485`, `MRR@10=0.6442`, `nDCG@5=0.6899`, `cold=61.75 ms`, `mean=30.53 ms`, `p95=45.71 ms`
  - `hybrid`: `P@3=0.3333`, `R@3=0.9091`, `R@5=0.9091`, `MRR@10=0.8461`, `nDCG@5=0.8459`, `cold=31.72 ms`, `mean=32.82 ms`, `p95=40.05 ms`
  - `hybrid_rerank`: `P@3=0.3636`, `R@3=1.0000`, `R@5=1.0000`, `MRR@10=0.9242`, `nDCG@5=0.9441`, `cold=660.85 ms`, `mean=175.37 ms`, `p95=203.30 ms`
- **Concurrent Hybrid Retrieval Load Test (fresh DB connection per request):**
  - `c=1`: 20/20 ok, `0.46 RPS`, `p50=56.41 ms`, `p95=111.96 ms`, `RSS=739.03 MB`
  - `c=5`: 20/20 ok, `2.16 RPS`, `p50=195.76 ms`, `p95=327.29 ms`, `RSS=755.99 MB`
  - `c=10`: 20/20 ok, `3.82 RPS`, `p50=454.89 ms`, `p95=593.89 ms`, `RSS=778.01 MB`
- **Key ingestion note:** In the captured JSON artifact, `chunks_table_mb` grew `0.05 → 0.12 → 0.24 MB` across 10/25/50 docs (confirming all 50 documents indexed), while `docs_indexed`/`failed` counters read `0`/`50` due to `res.pages`/`res.chunks` AttributeError (fixed in `runner.py` immediately after capture; re-run command documented in `docs/PHASE8_BENCHMARK_REPORT.md`).

## 3. Security Tests & Remaining Limitations
- `backend/tests/test_phase8_security_and_bench.py`: **3/3 PASSED** (IR metrics, deterministic corpus, ownership closure blocking legacy 3-arg calls, ACL-empty claims, cross-tenant claims, and post-revocation re-claims).
- Live Azure deployment, Microsoft Entra ID, Azure Key Vault, and interactive desktop browser click-through remain **NOT EXECUTED**.
- Migrations `011`–`013` are verified on isolated schemas; pending backup + explicit approval before applying to dev `public`.
- This benchmark covers 50 synthetic documents (not 5,000+ documents). Do not extrapolate production capacity directly.

