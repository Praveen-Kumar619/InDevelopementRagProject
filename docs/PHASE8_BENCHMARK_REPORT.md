# Phase 8 Benchmark Report (Measured Local Results)

**Environment:** Windows 11, Python 3.13.5, 15.69 GB RAM available to host Python (`psutil`), CPU-only inference (no CUDA GPU).
**Models:** `sentence-transformers/all-MiniLM-L6-v2` (`rev=1110a243fdf4706b3f48f1d95db1a4f5529b4d41`), `cross-encoder/ms-marco-MiniLM-L-6-v2` (`rev=c5ee24cb16019beea0893ab7796b1df96625c6b8`).
**Corpus:** 50 synthetic enterprise documents (seed `42`), 36 queries (33 answerable, 3 unanswerable), isolated temporary PostgreSQL schema.

## 1. Retrieval Ablation (33 Answerable Queries, `top_k=10`) — Measured

| Mode | P@3 | R@3 | R@5 | Hit@5 | MRR@10 | nDCG@5 | nDCG@10 | Cold (ms) | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.3636 | 1.0000 | 1.0000 | 1.0000 | **0.9242** | **0.9441** | **0.9441** | 44.95 | **4.75** | 4.95 | 5.94 |
| `dense` | 0.2727 | 0.8030 | 0.8485 | 0.8788 | 0.6442 | 0.6899 | 0.6961 | 61.75 | 30.53 | 28.89 | 45.71 |
| `hybrid` | 0.3333 | 0.9091 | 0.9091 | 0.9091 | 0.8461 | 0.8459 | 0.8759 | 31.72 | 32.82 | 32.27 | 40.05 |
| `hybrid_rerank` | 0.3636 | 1.0000 | 1.0000 | 1.0000 | **0.9242** | **0.9441** | **0.9441** | 660.85 | 175.37 | 173.23 | 203.30 |

**Interpretation:** On this synthetic corpus containing exact reference IDs (`HR-100`, `IT-101`, etc.), `bm25` achieves `MRR@10=0.9242` in **4.75 ms**, substantially outperforming `dense` (`0.6442`, `30.53 ms`). RRF `hybrid` improves sharply over `dense` (`0.8461`), and cross-encoder reranking lifts `hybrid` to `0.9242` at a **37× latency cost** vs BM25.

## 2. Concurrent Hybrid Retrieval Load Test — Measured

| Concurrency | Requests | Succeeded | Failed | Duration (s) | RPS | p50 (ms) | p95 (ms) | Process RSS (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 20 | 0 | 43.33 | 0.46 | 56.41 | 111.96 | 739.03 |
| 5 | 20 | 20 | 0 | 9.26 | 2.16 | 195.76 | 327.29 | 755.99 |
| 10 | 20 | 20 | 0 | 5.23 | 3.82 | 454.89 | 593.89 | 778.01 |

*Note:* Each worker opened a fresh PostgreSQL connection without pooling; `c=1` duration (`43.33 s`) reflects sequential per-connection/embedder setup overhead. Adding connection pooling (`psycopg_pool`) in a future phase is the highest-leverage latency optimization supported by this measurement.

## 3. PostgreSQL Storage Growth (50 Synthetic Docs) — Measured
- 10 docs: `chunks_table_mb=0.05`, `chunks_indexes_mb=0.06`, `chunks_total_mb=0.19` (`db=15.08 MB`)
- 25 docs: `chunks_table_mb=0.12`, `chunks_indexes_mb=0.06`, `chunks_total_mb=0.29` (`db=15.20 MB`)
- 50 docs: `chunks_table_mb=0.24`, `chunks_indexes_mb=0.09`, `chunks_total_mb=0.46` (`db=14.76 MB`)

*(Note on `docs_indexed` counter in `docs/phase8_bench/phase8_benchmark_results.json`: `runner.py` accessed `res.pages`/`res.chunks` instead of `res.page_count`/`res.chunk_count`, logging `failed=50` after all 50 documents actually committed to PostgreSQL. Fixed immediately in `runner.py`.)*

## 4. Reproduce
```powershell
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m app.benchmarking.runner --num-docs 50 --seed 42 --out-dir docs/phase8_bench
```

