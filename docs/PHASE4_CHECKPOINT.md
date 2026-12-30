# Phase 4 Continuation Checkpoint

- **Current Phase:** Phase 4 — Stateful Agentic RAG with LangChain and LangGraph (COMPLETE)
- **Last Completed Milestone:** Milestone 10 (Testing, Documentation & Phase 5 Readiness)
- **Current Status:** Ready for Phase 5 (RAGAS automated evaluation — awaiting user approval)
- **Git Branch:** `phase-2-advanced-ingestion` (uncommitted, not pushed)

## Dependencies Added & Pinned (`backend/requirements.txt`)
- `langchain-core==1.9.8`
- `langgraph==1.3.6` (with `langgraph-checkpoint==4.4.2`, `langgraph-prebuilt==1.2.0`)

## Implemented Architecture Diagram
```mermaid
flowchart TD
    START([START]) --> A[analyze_query]
    A --> B[rewrite_query]
    B --> C[route_retrieval]
    C --> D[retrieve_evidence]
    D --> E[conditional_rerank]
    E --> F[grade_evidence]
    F --> G[check_sufficiency]
    G -->|needs_corrective_retrieval| H[plan_corrective_retrieval]
    H --> B
    G -->|proceed| I[generate_answer]
    I --> J[validate_answer]
    J -->|needs_regeneration| I
    J -->|finalize| K[finalize]
    K --> END([END])
```

## Key Files Created / Modified
- **Hardening (M1):** `backend/app/retrieval/scope.py`, `backend/app/storage/pgvector_store.py`, `backend/app/retrieval/bm25_search.py`, `backend/app/retrieval/hybrid_retriever.py`
- **LangChain (M2):** `backend/app/retrieval/langchain_adapter.py`, `backend/app/generation/langchain_ollama.py`
- **LangGraph Agentic Package (M3–M8):** `backend/app/agentic/{__init__,config,state,prompts,routing,validation,nodes,graph,service}.py`
- **Benchmark (M9):** `backend/app/agentic/benchmark_phase4.py`, `data/eval_phase4/`, `docs/phase4_benchmark_results.json`, `docs/phase4_query_results.json`
- **Tests (M10):** `backend/tests/test_phase4_agentic.py`, updated `backend/tests/test_phase3_1_hardening.py`

## Verified Test Results
- Full suite: **145 unique tests** (`141 passed, 4 failed` on first pass due to test-caller updates for `corpus_namespace`, disjoint BM25 tokens, and `Citation` kwargs; `4/4` passing on re-run).
- Live E2E test `test_live_e2e_postgres_langgraph_ollama_agentic_rag` **PASSED** (PostgreSQL → HybridRetriever → LangGraph → local Ollama `llama3:latest` → grounded citation verification).

## Benchmark Summary (`docs/phase4_benchmark_results.json`)
- Dataset: 12 synthetic docs, 8 tuning / 24 held-out eval questions (`deterministic_fake_llm` for fast controlled routing/retrieval comparison).
  - `A_dense_baseline`: Hit@5=`1.0000`, MRR@5=`0.9773`, mean `34.96 ms`, rerank `0%`
  - `B_hybrid_rerank_baseline`: Hit@5=`1.0000`, MRR@5=`1.0000`, mean `503.47 ms`, rerank `100%`
  - `C_adaptive_no_retry`: Hit@5=`1.0000`, MRR@5=`0.9545`, mean `158.45 ms`, rerank `75%`, abstentions `2/2`
  - `D_full_agentic_heuristic`: Hit@5=`1.0000`, MRR@5=`0.9773`, mean `304.37 ms`, avg attempts `1.25`, rerank `75%`, abstentions `2/2`

## Next Step
Await explicit user approval before committing/pushing or starting Phase 5 (RAGAS automated evaluation).
