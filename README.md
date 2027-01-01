# Enterprise Agentic RAG Platform

A self-hosted, privacy-oriented enterprise knowledge retrieval platform built with **FastAPI**, **React + TypeScript**, **PostgreSQL + pgvector**, **LangChain**, **LangGraph**, **hybrid retrieval (BM25 + dense + RRF + cross-encoder reranking)**, and **local Ollama LLM inference** — designed to run completely locally with zero mandatory paid APIs or cloud services.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement & Motivation](#problem-statement--motivation)
3. [Main Capabilities](#main-capabilities)
4. [System Architecture](#system-architecture)
5. [Retrieval Pipeline](#retrieval-pipeline)
6. [Agentic Workflow (LangGraph)](#agentic-workflow-langgraph)
7. [Security Architecture](#security-architecture)
8. [Technology Stack](#technology-stack)
9. [Application Screenshots](#application-screenshots)
10. [Benchmark Results](#benchmark-results)
11. [Evaluation Methodology](#evaluation-methodology)
12. [Local & Docker Setup](#local--docker-setup)
13. [Demonstration Workflow](#demonstration-workflow)
14. [Repository Structure](#repository-structure)
15. [Testing and CI](#testing-and-ci)
16. [Known Limitations & Future Improvements](#known-limitations--future-improvements)
17. [Documentation Index](#documentation-index)

---

## Project Overview

This repository implements an end-to-end, multi-tenant **Enterprise Agentic RAG Platform** developed across Phases 1–10 as an undergraduate AI/ML engineering portfolio project. Unlike a simple single-file PDF chatbot, it combines:

- **Hybrid lexical + semantic retrieval** with Reciprocal Rank Fusion (RRF) and conditional cross-encoder reranking.
- **Stateful LangGraph orchestration** with query analysis, rewriting, adaptive routing, bounded corrective retrieval, evidence grading, answer validation, and safe abstention.
- **Defense-in-depth authorization** using local JWT authentication, RBAC, document-level ACLs, PostgreSQL Row-Level Security (RLS), separated database login roles, and transaction-bound document ownership.
- **Full local reproducibility** using Docker Compose, persistent PostgreSQL/model volumes, local Sentence Transformers, and host-based Ollama.

## Problem Statement & Motivation

Organizations store critical knowledge across PDFs, Word documents, manuals, and policy files. Two failure modes limit basic knowledge tools:

1. **Keyword search alone** misses paraphrases and semantic relationships.
2. **Unconstrained LLMs** lack access to private enterprise records and can hallucinate plausible-sounding but unsupported answers.

A reliable enterprise RAG system must retrieve **currently authorized** evidence, fuse complementary lexical and semantic signals, ground answers with **document- and page-level citations**, abstain when evidence is insufficient, and prevent unauthorized data from ever reaching a reranker, prompt, or conversation history.

## Main Capabilities

- **Multi-format document ingestion:** PDF (PyMuPDF), DOCX (`python-docx`), and TXT loaders with optional Tesseract OCR fallback, structured table extraction, text cleaning, and content-hash deduplication.
- **Configurable chunking:** `fixed`, `token` (using the `all-MiniLM-L6-v2` tokenizer), `recursive`, and `semantic` strategies with physical PDF page provenance.
- **Hybrid retrieval:** BM25 (`rank-bm25`), exact pgvector cosine search, RRF (`k=60`), and lazy thread-safe cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`).
- **Transactional BM25 cache invalidation:** Revision-tracked `corpus_revisions` table with PostgreSQL triggers ensures cached BM25 indexes stay aligned with committed database changes.
- **Stateful Agentic RAG (LangGraph + LangChain):** 11-node `StateGraph` with execution budgets, multi-turn conversation memory restoration, citation format validation, and explicit `fast_local` vs `fully_verified` profiles.
- **Enterprise security model:** Local JWT auth (`bcrypt`), tenant-scoped RBAC, document-level ACLs, PostgreSQL RLS, 3 separated DB login roles (`rag_app_login`, `rag_auth_login`, `rag_admin_login`), and security audit logging.
- **Production-style web app:** FastAPI REST API + React/TypeScript/Vite frontend served via Nginx with chat, citations, document upload/job polling, permission management, audit logs, and evaluation views.
- **Evaluation & benchmarking:** Genuine RAGAS integration (faithfulness, answer relevancy, context precision, context recall), deterministic metrics, versioned datasets, regression checking, and reproducible retrieval benchmarks.

## System Architecture

```mermaid
flowchart LR
    U[Browser] --> FE[rag_frontend<br/>React + Nginx :5173]
    FE -->|/api & /health| BE[rag_backend<br/>FastAPI :8000]
    BE --> AUTH[JWT + RBAC + ACL]
    BE --> LG[LangGraph StateGraph<br/>11 Nodes]
    LG --> RET[Hybrid Retriever<br/>BM25 + pgvector + RRF + Reranker]
    RET --> DB[(rag_pgvector<br/>PostgreSQL 17 + pgvector)]
    BE --> HF[(hf_cache Volume<br/>MiniLM Embeddings + Reranker)]
    LG --> OLL[Host Ollama :11434<br/>llama3:latest]
```

See [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md) for all seven detailed Mermaid diagrams (system, ingestion, hybrid retrieval, LangGraph state graph, security, ER schema, and deployment).

## Retrieval Pipeline

1. **Query preparation** — Normalizes query text and preserves tenant + retrieval-profile scope.
2. **BM25 sparse retrieval** — Tokenizes exact identifiers (`FIDO2`, `HR-100`, `SEV-1`) and scores against a revision-verified in-memory index.
3. **Dense vector retrieval** — Embeds the query with `sentence-transformers/all-MiniLM-L6-v2` (384 dims) and executes exact cosine distance search in pgvector (`1 - (embedding <=> query)`).
4. **Reciprocal Rank Fusion (RRF)** — Fuses ranked lists deterministically (`sum(1 / (k + rank))`, default `k=60`) with duplicate and metadata conflict checks.
5. **Conditional cross-encoder reranking** — Scores top candidates jointly with `cross-encoder/ms-marco-MiniLM-L-6-v2` when reranking is enabled, with fail-safe fallback to RRF ordering.
6. **Grounded generation** — Wraps selected chunks in `<source id="S#">` XML delimiters, enforces citation references, and validates output before returning.

## Agentic Workflow (LangGraph)

The platform uses a genuine LangGraph `StateGraph` (`backend/app/agentic/graph.py`) with 11 explicit nodes:

`START → analyze_query → rewrite_query → route_retrieval → retrieve_evidence → conditional_rerank → grade_evidence → check_sufficiency`

- If evidence is insufficient and budget remains: `plan_corrective_retrieval → rewrite_query` (bounded retry loop).
- Otherwise: `generate_answer → validate_answer` (which can route back to `plan_corrective_retrieval`, `generate_answer`, or `finalize → END`).

Two execution profiles are supported:
- **`fast_local` (default):** Deterministic heuristics for grading/grounding to keep CPU latency practical.
- **`fully_verified`:** Enables optional LLM-based evidence grading and grounding checks at higher local inference cost.

## Security Architecture

Defense in depth is enforced across five layers:

1. **Authentication:** Local JWT tokens signed with `RAG_JWT_SIGNING_SECRET` (`bcrypt` password hashing, rate-limited login).
2. **Application RBAC & ACLs:** Tenant membership, roles (`tenant_admin`, `document_manager`, `knowledge_reader`, `auditor`), group memberships, and document/version ACLs.
3. **PostgreSQL Row-Level Security (RLS):** Explicit `SELECT`/`INSERT`/`UPDATE`/`DELETE` policies on `documents`, `document_pages`, and `chunks`, plus transaction-bound document ownership claims (migration `015_phase_9_trusted_doc_claims`).
4. **Separated database login roles:**
   - `rag_app_login` — Runtime retrieval, chat, and document queries under RLS.
   - `rag_auth_login` — Narrowly scoped credential verification only.
   - `rag_admin_login` — RBAC, group, and ACL management.
5. **Authorization revalidation & history safety:** Protected evidence is revalidated before generation and before restoring prior conversation turns, so revoked document content cannot leak through follow-up questions.

## Technology Stack

| Layer | Technologies |
|---|---|
| **Backend & API** | Python 3.13, FastAPI, Pydantic, `psycopg` 3, Uvicorn |
| **Database** | PostgreSQL 17, `pgvector` (exact cosine distance), versioned SQL migrations (`001`–`015`) |
| **Retrieval & ML** | `sentence-transformers` (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`), `rank-bm25`, CPU-only PyTorch, NumPy |
| **Agent Orchestration** | `langchain-core`, `langgraph` (`StateGraph`, `InMemorySaver`) |
| **LLM Inference** | Local Ollama (`llama3:latest` via stdlib HTTP client) |
| **Ingestion & OCR** | PyMuPDF (`fitz`), `python-docx`, Tesseract OCR (`pytesseract`), Pillow |
| **Evaluation** | RAGAS, custom deterministic retrieval & grounding evaluators, regression CLI |
| **Frontend** | React, TypeScript, Vite, Nginx |
| **Security** | PyJWT, `bcrypt`, `cryptography`, PostgreSQL RLS |
| **DevOps & CI** | Docker, Docker Compose, PowerShell backup script, GitHub Actions (`ci-eval.yml`) |

## Application Screenshots

> Actual desktop browser screenshots have not been committed yet. Capture sanitized fictional-data screenshots following the exact checklist in [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md#screenshot-checklist) and place them under `docs/assets/screenshots/`.

## Benchmark Results

### Phase 8.1 Corrected Synthetic Retrieval Ablation (`docs/phase8_1_bench/`)

- **Corpus:** 50 synthetic enterprise TXT documents (seed `42`), 150 source units, 150 embeddings, 36 queries (33 answerable, 3 unanswerable).
- **Ingestion:** `50/50` succeeded, `0` failed, `52.75 s` total (includes initial model loading: first 10 docs `46.40 s`, remaining 40 docs `6.35 s`), `56.87 docs/min` overall.

| Method | Precision@5 | Recall@5 | Hit@5 | MRR@10 | nDCG@5 | Mean Latency | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.2182 | 1.0000 | 1.0000 | **0.9242** | **0.9441** | **9.72 ms** | **12.20 ms** |
| `dense` | 0.1758 | 0.8485 | 0.8788 | 0.6442 | 0.6899 | 64.87 ms | 76.05 ms |
| `hybrid` (RRF) | 0.2000 | 0.9091 | 0.9091 | 0.8470 | 0.8459 | 69.72 ms | 80.48 ms |
| `hybrid_rerank` | 0.2182 | 1.0000 | 1.0000 | **0.9242** | **0.9441** | 532.09 ms | 580.14 ms |

**Key takeaway:** On this identifier-heavy synthetic corpus, `bm25` matched `hybrid_rerank` on aggregate relevance while running ~55× faster. Hybrid RRF substantially outperformed `dense` alone, and reranking restored `MRR@10=0.9242` at a significant CPU latency cost.

### Concurrent Direct Retrieval Load (`docs/phase8_1_bench/`)

- `1 worker`: `0.45 RPS` (`p50=80.40 ms`, `p95=140.33 ms`, `20/20` OK)
- `5 workers`: `2.19 RPS` (`p50=148.10 ms`, `p95=191.34 ms`, `20/20` OK)
- `10 workers`: `3.73 RPS` (`p50=480.44 ms`, `p95=520.45 ms`, `20/20` OK)

*(Direct retrieval component test, not authenticated FastAPI throughput.)*

For historical Phase 5 / 5.1 RAGAS scores, sample sizes, and methodological caveats, see [docs/FINAL_BENCHMARK_REPORT.md](docs/FINAL_BENCHMARK_REPORT.md).

## Evaluation Methodology

- **Retrieval metrics:** `Precision@K`, `Recall@K`, `Hit@K`, `MRR@K`, `nDCG@K`.
- **End-to-end deterministic metrics:** Retrieved evidence recall, generation-context coverage, expected fact coverage, citation validity, abstention accuracy, prompt-injection resistance.
- **RAGAS metrics:** Faithfulness, Answer Relevancy, Context Precision, Context Recall (evaluated with explicit denominators separating applicable samples from abstentions/failures).
- **Regression gate:** `python -m app.evaluation.regression` validates dataset manifest hashes, sample counts, and metric ranges with exit codes `0` (pass), `1` (regression), `2` (invalid/incompatible artifact).

## Local & Docker Setup

Full step-by-step instructions (including fresh vs existing database guidance and troubleshooting) are in [docs/LOCAL_DEPLOYMENT_GUIDE.md](docs/LOCAL_DEPLOYMENT_GUIDE.md) and [docs/APPLICATION_SETUP.md](docs/APPLICATION_SETUP.md).

### Prerequisites

- Docker Desktop (with Compose v2)
- Python 3.13+ (for local migration/bootstrap scripts)
- Local [Ollama](https://ollama.com/) with `llama3:latest` pulled (`ollama pull llama3:latest`)

### Quick Start (Docker Compose)

1. **Configure environment:** Copy `.env.example` to `.env` and populate strong random values for all required DB passwords, `RAG_JWT_SIGNING_SECRET` (32+ chars), and connection URLs. **Never commit `.env`.**
2. **Start PostgreSQL:**
   ```powershell
   docker compose up -d postgres
   ```
3. **Apply migrations & bootstrap roles/demo users (fresh DB):**
   ```powershell
   cd backend
   python -m app.storage.migrations --apply
   python -m app.core.bootstrap `
     --app-password $env:RAG_APP_PASSWORD `
     --auth-password $env:RAG_AUTH_PASSWORD `
     --admin-password $env:RAG_ADMIN_PASSWORD `
     --demo-password <STRONG_DEMO_PASSWORD>
   ```
4. **Populate local Hugging Face model cache (one-time):**
   ```powershell
   docker compose --profile app run --rm -e RAG_OFFLINE_MODELS=0 backend python -m app.core.prepare_models
   ```
5. **Start the complete stack:**
   ```powershell
   docker compose --profile app up -d
   ```
6. **Verify health & open app:**
   - Frontend: http://127.0.0.1:5173
   - Swagger API Docs: http://127.0.0.1:8000/docs
   - Readiness probe: http://127.0.0.1:8000/health/ready
7. **Safe shutdown (preserves database & model volumes):**
   ```powershell
   docker compose --profile app down
   ```

## Demonstration Workflow

See [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) for a 3–5 minute live demo script covering login, fictional PDF upload, grounded citations, follow-up pronoun resolution, unsupported abstention, and document access isolation.

## Repository Structure

```text
├── backend/
│   ├── app/
│   │   ├── agentic/        # LangGraph 11-node StateGraph, routing, validation
│   │   ├── api/            # FastAPI routers, DI container, Pydantic schemas
│   │   ├── benchmarking/   # Phase 8/8.1 corpus, metrics, and runner
│   │   ├── core/           # Config, 3-role bootstrap, model cache initializer
│   │   ├── embeddings/     # Local Sentence Transformer embedder
│   │   ├── evaluation/     # RAGAS, deterministic metrics, regression checker
│   │   ├── generation/     # Ollama client, LangChain wrapper, grounded prompts
│   │   ├── ingestion/      # PDF/DOCX/TXT loaders, OCR, tables, chunkers
│   │   ├── retrieval/      # BM25, pgvector, RRF, cross-encoder, scope guards
│   │   ├── security/       # JWT auth, RBAC, ACL repo, RLS wrapper, auditing
│   │   └── storage/        # PgVectorStore, schema.sql, migrations 001–015
│   └── tests/              # Unit, integration, postgres, ollama & security tests
├── frontend/               # React + TypeScript + Vite + Nginx reverse proxy
├── docs/                   # Architecture, benchmarks, learning guide, checkpoints
├── scripts/                # PostgreSQL backup helper (backup_postgres.ps1)
├── .github/workflows/      # GitHub Actions CI & evaluation validation
├── docker-compose.yml      # Local postgres + backend + frontend orchestration
└── .env.example            # Environment variable template (no real secrets)
```

## Testing and CI

- **Pytest suites** use markers (`not integration and not postgres and not ollama`, `integration`, `postgres`, `ollama`) with isolated temporary PostgreSQL schemas so development data in `public` is never altered.
- **GitHub Actions** (`.github/workflows/ci-eval.yml`) defines automated validation checks including Docker Compose configuration validation and regression-checker tests.
- **Local verification status (Phase 9.1 deployment):** `rag_pgvector`, `rag_backend`, and `rag_frontend` healthy; `/health/ready` reports `ready`, `database=true`, `restricted_runtime_role=true`, `retrieval_ready=true`, `inference_ready=true`, `ollama_available=true`; offline model loading verified; all 3 restricted DB logins verified.

## Known Limitations & Future Improvements

- **Small synthetic benchmarks:** Current retrieval and evaluation results use synthetic corpora (14–50 documents), with some ambiguous relevance labels noted in the Phase 8.1 review. They do not establish production-scale capacity.
- **CPU-only inference latency:** Local `llama3:latest` generation and cross-encoder reranking run on CPU (seconds to tens of seconds per RAG turn).
- **Pending fresh evaluations:** A fresh conventional-vs-Agentic comparison and 4-metric RAGAS run on the 50-document corpus have not yet been executed; historical Phase 5 / 5.1 artifacts are preserved separately.
- **Local deployment boundary:** Bound to `127.0.0.1` for local self-hosted operation; public internet deployment would require TLS termination, distributed rate limiting, managed secrets, connection pooling (`psycopg_pool`), and horizontal scaling.
- **Optional future work:** Connection pooling, HNSW/IVFFlat ANN indexing benchmarks on larger corpora, persistent LangGraph checkpointer (`AsyncPostgresSaver`), and remote CI execution verification.

## Documentation Index

- [System Architecture & Diagrams](docs/SYSTEM_ARCHITECTURE.md)
- [Final Benchmark Report](docs/FINAL_BENCHMARK_REPORT.md)
- [Complete Project Learning Guide](docs/PROJECT_LEARNING_GUIDE.md)
- [Codebase Walkthrough](docs/CODEBASE_WALKTHROUGH.md)
- [Architecture Decisions (ADRs)](docs/ARCHITECTURE_DECISIONS.md)
- [Demo Guide & Screenshot Checklist](docs/DEMO_GUIDE.md)
- [Interview Preparation & Resume Bullets](docs/INTERVIEW_PREPARATION.md)
- [Local Deployment Guide](docs/LOCAL_DEPLOYMENT_GUIDE.md)
- [Security Architecture](docs/SECURITY_ARCHITECTURE.md)
- [API Reference](docs/API_REFERENCE.md)
- [Project Progress History](docs/PROJECT_PROGRESS.md)
