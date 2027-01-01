# Final Benchmark & Experimental Report

This report consolidates **verified measurements** from existing repository artifacts across Phases 2.1 through 9.1. No synthetic or unmeasured values are included, and historical artifacts are clearly separated from pending experiments.

---

## 1. Ingestion Results — Phase 8.1 Corrected Corpus

**Source artifact:** `docs/phase8_1_bench/phase8_benchmark_results.json`
**Environment:** Windows 11, Python 3.13.5, CPU-only inference, isolated PostgreSQL schema.
**Dataset:** 50 synthetic enterprise **TXT** documents (seed `42`), **150 paragraph-based source units** (not physical PDF pages), 150 chunks, 150 embeddings (`sentence-transformers/all-MiniLM-L6-v2`, `rev=1110a243fdf4706b3f48f1d95db1a4f5529b4d41`).

| Checkpoint | Attempted | Indexed | Failed | Source Units | Embeddings | Cumulative Time | Docs/Min | Chunks/Sec | Process RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 docs | 10 | 10 | 0 | 30 | 30 | 46.40 s | 12.93 | 0.65 | 594.14 MB |
| 25 docs | 25 | 25 | 0 | 75 | 75 | 48.81 s | 30.73 | 1.54 | 594.44 MB |
| 50 docs | 50 | 50 | 0 | 150 | 150 | **52.75 s** | **56.87** | **2.84** | 594.98 MB |

- **Model initialization overhead:** The first 10 documents took `46.40 s` because the local embedding model loaded inside the measurement window. The remaining 40 documents took only **`6.35 s`** (`~6.3 docs/s` warm throughput).
- **PostgreSQL storage at 50 docs:** `chunks_table_mb=0.24`, `chunks_indexes_mb=0.09`, `chunks_total_mb=0.46` (`database_size_mb=13.76`).

*(Note: An earlier Phase 8 run in `docs/PHASE8_BENCHMARK_REPORT.md` had a counter bug logging `failed=50` after commits succeeded due to reading `res.pages` instead of `res.page_count`. That bug was fixed before producing `docs/phase8_1_bench/`.)*

---

## 2. Retrieval Ablation Study — Phase 8.1 (50 Synthetic Docs, 33 Answerable Queries)

**Source artifacts:** `docs/phase8_1_bench/phase8_benchmark_results.json`, `docs/phase8_1_bench/phase8_retrieval_ablation.csv`.
**Queries:** 36 total (33 answerable, 3 unanswerable), `top_k=10`.

| Method | P@3 | P@5 | R@5 | Hit@5 | MRR@10 | nDCG@5 | nDCG@10 | Cold (ms) | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.3636 | 0.2182 | 1.0000 | 1.0000 | **0.9242** | **0.9441** | **0.9441** | 55.69 | **9.72** | **9.36** | **12.20** |
| `dense` | 0.2727 | 0.1758 | 0.8485 | 0.8788 | 0.6442 | 0.6899 | 0.6961 | 84.33 | 64.87 | 65.40 | 76.05 |
| `hybrid` (RRF) | 0.3333 | 0.2000 | 0.9091 | 0.9091 | 0.8470 | 0.8459 | 0.8769 | 66.82 | 69.72 | 68.47 | 80.48 |
| `hybrid_rerank` | 0.3636 | 0.2182 | 1.0000 | 1.0000 | **0.9242** | **0.9441** | **0.9441** | 1188.59 | 532.09 | 535.71 | 580.14 |

### Metric Visualization (`MRR@10` & `Mean Latency`)

```mermaid
xychart-beta
    title "Phase 8.1 Retrieval Quality (MRR@10)"
    x-axis ["BM25", "Dense", "Hybrid RRF", "Hybrid + Rerank"]
    y-axis "MRR@10" 0 --> 1
    bar [0.9242, 0.6442, 0.8470, 0.9242]
```

### Interpretation & Caveats
- **Why BM25 matched reranked hybrid:** The synthetic corpus contains exact enterprise-style reference identifiers (`HR-100`, `IT-101`, etc.), which strongly favor lexical term matching.
- **Ambiguous labels caveat:** Independent review noted ambiguity in some benchmark relevance labels in the synthetic 50-doc set.
- **Quality-vs-latency trade-off:** `hybrid` RRF improved sharply over `dense` alone (`MRR@10`: `0.6442` → `0.8470`). Cross-encoder reranking lifted `hybrid` to `0.9242`, matching `bm25`, at roughly **55× higher mean CPU latency** (`532.09 ms` vs `9.72 ms`).
- **Smaller-corpus comparison (Phase 5, 28 answerable eval queries, 14 synthetic docs):** `dense` MRR@5 `0.9286` (`18.20 ms`), `bm25` `0.9357` (`3.60 ms`), `hybrid` `0.9464` (`23.04 ms`), **`hybrid_rerank` `0.9821` (`270.32 ms`)**. This shows cross-encoder reranking *did* beat BM25 on a less identifier-dominated question mix.

---

## 3. Agentic RAG & RAGAS Evaluation — Historical Phases 5 & 5.1

**Important:** A fresh conventional-vs-Agentic RAG comparison and 4-metric RAGAS run on the **50-document Phase 8.1 corpus** remains **PENDING** and was not rerun in Phase 10. Below are the verified historical real-model (`llama3:latest` via local Ollama) results.

### Phase 5 Historical 6-Question Real-Model Run (`docs/phase5_benchmark_results.json`)
- **Dataset:** `phase5-v1` (14 synthetic docs, 6 held-out questions: 5 answerable + 1 unsupported).
- **Models:** Generation = `llama3:latest`; RAGAS judge = `llama3:latest` (**shared-model bias caveat**).

| Configuration | Retrieval Recall | Gen Context Recall | Expected Fact Coverage | Complete Answers | Correct Abstention | Incorrect Abstention | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B_hybrid_rerank_rag` | 1.00 | 1.00 | 1.00 | 5/5 | 1/1 | 0/5 | 27.81 s |
| `D_full_agentic` | 1.00 | 0.80 | 0.70 | 3/5 | 1/1 | 1/5 | 28.11 s |

- **Phase 5 RAGAS (2 metrics only):**
  - `B_hybrid_rerank_rag`: `context_recall=1.00` (5/6 evaluated, 1 skipped/unsupported), `faithfulness=1.00` (5/6 evaluated).
  - `D_full_agentic`: `context_recall=1.00` (4/6 evaluated, 2 skipped), `faithfulness=1.00` (4/6 evaluated).
- **Honest finding:** On this small 6-question run (with LLM-based grading disabled in config D), conventional `hybrid_rerank` outperformed `D_full_agentic` because the agent discarded 1 piece of evidence before generation and abstained on 1 answerable question.

### Phase 5.1 4-Metric RAGAS Candidate Smoke Run (`docs/phase5_1_candidate/benchmark_results.json`)
- **Dataset:** `phase5-v1`, 3-question subset (`e01`, `e17`, `e28`: 2 answerable + 1 unsupported), config `B_hybrid_rerank_rag`, real local `llama3:latest` for both generation and judging.
- **Deterministic metrics:** `expected_fact_coverage=1.00`, `correct_abstentions=1/1`, `incorrect_abstentions=0/2`, `citation_failure_rate=0.00`, `mean_latency=35.90 s`.
- **4 RAGAS metrics (all 2/2 applicable samples evaluated, 1 unsupported sample marked inapplicable):**
  - `faithfulness`: **`1.0000`**
  - `answer_relevancy`: **`0.7758`**
  - `context_precision`: **`1.0000`**
  - `context_recall`: **`1.0000`**
- **Caveats:** Very small sample (`n=2` answerable), same local model used as generator and judge, and no approved modern CI regression baseline promoted yet.

---

## 4. Concurrent Direct Retrieval & Local Deployment Metrics

### Concurrent Retrieval (`docs/phase8_1_bench/phase8_benchmark_results.json`)
Direct retrieval component benchmark (NOT authenticated FastAPI HTTP throughput):

| Workers | Total Requests | Succeeded | Failed | Duration (s) | RPS | p50 (ms) | p95 (ms) | Process RSS (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 20 | 0 | 44.08 | 0.45 | 80.40 | 140.33 | 738.21 |
| 5 | 20 | 20 | 0 | 9.15 | 2.19 | 148.10 | 191.34 | 753.46 |
| 10 | 20 | 20 | 0 | 5.36 | 3.73 | 480.44 | 520.45 | 777.57 |

### Local Docker Deployment Verification (Phase 9.1)
- **Backend image (`indevelopementragproject-backend:latest`):** `3.39 GB` (context `2.49 MB`, CPU-only PyTorch, Tesseract OCR, non-root `ragapp`).
- **Frontend image (`indevelopementragproject-frontend:latest` / `:phase9`):** `74 MB` (`node:22-alpine` → `nginx:1.27-alpine`).
- **Live health check:** `/health/ready` verified HTTP `200` both directly (`:8000`) and via Nginx proxy (`:5173`) with `status="ready"`, `database=true`, `restricted_runtime_role=true`, `retrieval_ready=true`, `inference_ready=true`, `ollama_available=true`.
- **Offline model verification:** Loaded `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` from `hf_cache` with `RAG_OFFLINE_MODELS=1` (`fallback_used=False`).
- **Database backup:** `scripts/backup_postgres.ps1` backup created and restore-tested before applying migrations `011`–`015`.

---

## 5. Conclusions & Open Experiments

1. **What the results establish:** Hybrid retrieval reliably closes the gap between sparse and dense retrieval across datasets; BM25 excels on identifier-heavy enterprise text at sub-10 ms latency; cross-encoder reranking improves ranking on paraphrase/mixed queries (Phase 5) at higher CPU cost.
2. **What remains unverified:** Production-scale throughput (thousands of docs), authenticated HTTP load capacity, fresh Agentic-vs-Conventional comparison on the 50-doc corpus, and larger-sample RAGAS evaluation with an independent judge model.
3. **Why Agentic RAG is still valuable (when configured carefully):** Even when single-pass hybrid retrieval performs best on straightforward queries, LangGraph enables bounded corrective retrieval, adaptive strategy selection, follow-up memory restoration, and structured validation/abstention on ambiguous or multi-hop queries.

