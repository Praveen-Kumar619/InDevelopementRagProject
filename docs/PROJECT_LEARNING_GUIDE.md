# Complete Project Learning Guide

This guide teaches the concepts behind the **Enterprise Agentic RAG Platform** from beginner level to interview-ready engineering depth, anchored directly in the actual repository code.

---

## 1. RAG Fundamentals

- **Simple explanation:** An LLM is like a brilliant generalist who studied the public internet before a cutoff date — it does not know your company's private 2027 HR handbook. **Retrieval-Augmented Generation (RAG)** gives the LLM an open-book exam: first search authorized company documents, then ask the LLM to answer *only* from those excerpts and cite them.
- **Why we need it:** Prevents outdated knowledge, avoids expensive retraining for frequently changing policies, reduces (though does not eliminate) hallucinations, and enables document-level access control.
- **RAG vs Fine-Tuning:**
  - *RAG* injects **up-to-date, access-controlled facts** at query time with citations.
  - *Fine-tuning* adjusts model **style, tone, or task format**, and cannot easily enforce per-user document ACLs or instant document deletion.
- **Limitations:** If retrieval misses the right paragraph, the generator cannot answer accurately. Even with retrieved context, an LLM can misread or over-extrapolate.
- **Where in repo:** `backend/app/generation/rag_pipeline.py`, `backend/app/generation/prompts.py`.
- **Hands-on exercise:** Ask an unsupported question (e.g., *"What is the international relocation budget?"*) in the UI and inspect why `AnswerStatus.INSUFFICIENT_EVIDENCE` is returned with 0 citations.

---

## 2. Document Ingestion

- **Simple explanation:** Before a document can be searched, we extract its text cleanly, preserve where each piece came from (file name + physical page number), split it into bite-sized chunks, and turn each chunk into a numeric vector.
- **Key concepts in our pipeline:**
  - **Loaders:** `PDFLoader` (PyMuPDF), `DOCXLoader` (`python-docx`), `TXTLoader` (strict UTF-8).
  - **OCR fallback:** `ocr.py` invokes local Tesseract OCR when a PDF page has no embedded text.
  - **Tables:** `table_extractor.py` extracts structured PDF/DOCX tables while avoiding duplicate overlapping text.
  - **Cleaning:** `text_cleaner.py` fixes ligatures/soft hyphens/whitespace while preserving `raw_text`.
  - **Chunking:** `chunkers.py` supports `fixed`, `token` (aligned to `all-MiniLM-L6-v2`'s 256-token limit), `recursive`, and `semantic`. Overlap prevents cutting a sentence's subject from its answer.
  - **Provenance & Deduplication:** Every document gets a UUID4 `document_id`, SHA-256 `content_hash`, `document_version`, and `tenant_id`. Chunks track `physical_page_number` separately from logical `unit_index` so table units on PDF page 1 still cite **Page 1**.
- **Code trace:** `DocumentLoaderRegistry` → `clean_pages()` → `chunk_pages_with_strategy()` → `LocalEmbedder.embed_chunks()` → `PgVectorStore.ingest_document()`.
- **Hands-on exercise:** Upload a 2-page PDF and inspect `documents`, `document_pages`, and `chunks` row counts in PostgreSQL.

---

## 3. Embeddings & Dense Vector Retrieval

- **Simple explanation:** An embedding turns a sentence into a list of 384 numbers (`float32` vector) so that sentences with similar *meaning* sit close together in space — even when they use different words (e.g., *"vacation days"* vs *"annual leave"*).
- **Bi-encoder architecture:** `sentence-transformers/all-MiniLM-L6-v2` encodes the query and each document chunk *independently*. Because document vectors are precomputed and stored in PostgreSQL (`vector(384)`), search only needs to embed the user's query once.
- **Cosine similarity worked example:**
  Suppose normalized vectors are `q = [0.8, 0.6]` and `d = [0.6, 0.8]`:
  `cos(q, d) = (0.8 * 0.6) + (0.6 * 0.8) = 0.48 + 0.48 = 0.96` (very similar; `1.0` = identical direction, `0.0` = orthogonal).
- **Exact search vs ANN:** Our `PgVectorStore.search_similar()` uses **exact cosine distance** (`1 - (embedding <=> query)`). It does **not** currently use HNSW or IVFFlat approximate indexes — exact search is accurate and fast on small/medium corpora, while ANN indexes are a future step once benchmarking justifies the recall-vs-speed trade-off.
- **Where in repo:** `backend/app/embeddings/embedder.py`, `backend/app/storage/pgvector_store.py`, `backend/app/retrieval/vector_search.py`.
- **Hands-on exercise:** Run `python -m pytest -m integration` to verify real offline embedding generation and 384-dim output.

---

## 4. BM25 Sparse Retrieval

- **Simple explanation:** BM25 is the classic keyword search formula used by search engines. It rewards chunks that contain the exact words in the query, gives extra weight to *rare* words (IDF), and prevents long documents from dominating just because they are long.
- **Formula intuition:**
  $$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
  - `f(t, d)`: how many times term `t` appears in chunk `d`.
  - `k1` (saturation): seeing `"VPN"` 10 times is better than once, but not 10× better.
  - `b` (length norm): penalizes overly long chunks.
- **Worked intuition:** If a user asks for `"HR-100"` or `"FIDO2"`, dense embeddings may blur it with other HR/auth acronyms, while BM25 matches the **exact identifier** directly. That is why BM25 scored `MRR@10 = 0.9242` in **9.72 ms** on our Phase 8.1 identifier-heavy synthetic corpus!
- **Cache invalidation:** `BM25IndexManager` keeps an in-memory index keyed by `(corpus_namespace, tenant_id, retrieval_profile, ...)`, and checks PostgreSQL's trigger-maintained `corpus_revisions` table so deleted or updated documents are never served stale.
- **Where in repo:** `backend/app/retrieval/bm25_search.py`, migration `007_phase_3_1_corpus_revisions`.
- **Hands-on exercise:** Compare BM25 vs Dense results on a query with an exact code (`ACME-HR-2027-V1`) vs a paraphrase (*"time off per year"*).

---

## 5. Hybrid Retrieval & Reciprocal Rank Fusion (RRF)

- **Simple explanation:** BM25 scores can be unbounded (e.g., `12.4`), while cosine similarity is in `[-1, 1]`. Adding them directly is unfair. **RRF** ignores raw scores and combines **rank positions** instead.
- **RRF Formula:**
  $$\text{RRF}(d) = \sum_{r \in \text{lists}} \frac{1}{k + \text{rank}_r(d)}$$
  (default `k = 60` in `backend/app/retrieval/fusion.py`).
- **Worked example (k = 60):**
  - Chunk A is Rank 1 in BM25 and Rank 4 in Dense: `1/61 + 1/64 = 0.01639 + 0.01563 = 0.03202`.
  - Chunk B is Rank 2 in BM25 and Rank 1 in Dense: `1/62 + 1/61 = 0.01613 + 0.01639 = 0.03252`.
  - Chunk B wins because it ranks strongly in *both* retrieval lists.
- **Where in repo:** `backend/app/retrieval/fusion.py`, `backend/app/retrieval/hybrid_retriever.py`.
- **Hardening details:** Deduplicates repeated `chunk_id` entries within each list and rejects conflicting `tenant_id`, `document_id`, `document_version`, or `retrieval_profile` metadata.

---

## 6. Cross-Encoder Reranking

- **Bi-encoder vs Cross-encoder:**
  - *Bi-encoder* (`all-MiniLM-L6-v2`): encodes query and chunk **separately** → fast, good for scanning thousands of chunks.
  - *Cross-encoder* (`ms-marco-MiniLM-L-6-v2`): feeds `[CLS] query [SEP] chunk [SEP]` into the transformer **together** so every query word attends to every chunk word → much finer relevance judgment, but **slower** (cannot run over the entire corpus).
- **Two-stage pattern:** Retrieve top candidates fast with Hybrid RRF, then rerank only the top candidates with the cross-encoder.
- **Where in repo:** `backend/app/retrieval/reranker.py` (thread-safe lazy loading, `fallback_used` guard to return RRF order if reranking fails).
- **Measured trade-off:** On Phase 8.1 (CPU), `hybrid_rerank` averaged `532.09 ms` vs `69.72 ms` for `hybrid` and `9.72 ms` for `bm25`. On Phase 5's mixed 14-doc set, it improved MRR@5 from `0.9464` to `0.9821`.

---

## 7. Where LangChain Is (and Is Not) Used

Honest distinction matters in interviews:
- **Actually implemented with `langchain-core`:**
  - `EnterpriseLangChainRetriever` (`BaseRetriever` returning lossless `Document` objects) in `backend/app/retrieval/langchain_adapter.py`.
  - `LocalOllamaChatModel` (`BaseChatModel` preserving loopback-only transport, redirect/proxy blocks, and truncation metadata) + `invoke_structured_prompt()` in `backend/app/generation/langchain_ollama.py`.
- **Manually engineered (NOT hidden behind a LangChain black box):**
  - PDF/DOCX/TXT ingestion, OCR, table extraction, chunking, BM25, pgvector cosine search, RRF fusion, cross-encoder reranking, corpus revision tracking, and RBAC/ACL/RLS enforcement.

---

## 8. LangGraph & Agentic RAG

- **Conventional RAG:** Fixed straight line: retrieve → generate → return.
- **Agentic RAG (our `StateGraph`):** A stateful graph (`backend/app/agentic/graph.py`) that routes, evaluates sufficiency, optionally rewrites/retries within strict budgets, validates citations/coverage, and safely abstains.
- **Actual 11 nodes:** `analyze_query` → `rewrite_query` → `route_retrieval` → `retrieve_evidence` → `conditional_rerank` → `grade_evidence` → `check_sufficiency` → (`plan_corrective_retrieval` loop *or* `generate_answer`) → `validate_answer` → (`plan_corrective_retrieval` *or* `generate_answer` *or* `finalize`).
- **Key interview nuance:** Agentic orchestration does **not** mean every query executes multiple LLM loops. Simple queries finish in one bounded pass; ambiguous/insufficient ones trigger bounded recovery.
- **`fast_local` vs `fully_verified`:** `fast_local` (default) uses deterministic heuristics for evidence grading and grounding validation to stay responsive on CPU; `fully_verified` turns on optional LLM-based grading/grounding checks.
- **Memory:** Follow-up history is persisted in PostgreSQL (`conversations`, `conversation_messages`) and re-authorized against current ACLs before restoring into a new graph invocation.

---

## 9. Evaluation & RAGAS

- **Retrieval metrics (worked intuition):**
  - Suppose relevant doc is at rank **2** out of 5 returned:
    - `Hit@5 = 1.0`, `Recall@5 = 1.0` (1/1 relevant found), `Precision@5 = 0.2` (1/5 returned is relevant), `RR = 1/2 = 0.5`.
    - `MRR` averages reciprocal ranks across all queries.
    - `nDCG@K` rewards placing highly relevant documents near rank 1 with logarithmic discounting (`1 / log2(rank + 1)`).
- **RAGAS 4 metrics:**
  1. **Faithfulness:** Are claims in the answer supported by the retrieved context?
  2. **Answer Relevancy:** Does the answer directly address the user's question?
  3. **Context Precision:** Are relevant chunks ranked near the top of the retrieved context?
  4. **Context Recall:** Did the retrieved context capture the information needed for the reference answer?
- **Honest caveats:** Our historical Phase 5/5.1 RAGAS runs used the **same local `llama3:latest` model** for both generation and judging (shared-model bias), on small synthetic subsets.
- **Where in repo:** `backend/app/evaluation/` (`ragas_evaluator.py`, `deterministic_metrics.py`, `regression.py`, `dataset.py`).

---

## 10. Security Architecture

- **Authentication vs Authorization:** Authentication proves *who you are* (JWT signed by `RAG_JWT_SIGNING_SECRET`, `bcrypt` password hash). Authorization decides *what you may read or modify* (tenant membership + RBAC + document ACLs + PostgreSQL RLS).
- **Why both RBAC and ACLs?** RBAC controls *capabilities* (e.g., `document_manager` can upload), while ACLs control *which specific document version* a user or group can read.
- **Why PostgreSQL RLS in addition to Python checks?** Defense in depth: even if an application query forgot a `WHERE` filter, PostgreSQL enforces `SELECT`/`INSERT`/`UPDATE`/`DELETE` policies using `FORCE ROW LEVEL SECURITY`.
- **Why 3 separated DB login roles?** Least privilege: `rag_auth_login` only checks credentials; `rag_admin_login` manages RBAC/groups/ACLs; `rag_app_login` executes runtime queries under RLS.
- **Migration 015 ownership closure:** Prevents an unauthorized uploader from claiming an existing ACL-empty document by binding `document_ingestion_claims` inside the document creation transaction trigger.
- **Revocation & history safety:** Before reusing prior conversation turns or returning final answers, the backend revalidates `document_id + document_version` against current ACLs.
- **Prompt injection limitation:** XML `<source>` delimiters and strict grounding instructions reduce prompt injection risk, but no prompt-only defense guarantees 100% immunity.

---

## 11. Backend, Docker & Deployment

- **FastAPI:** Async-friendly REST API with Pydantic validation, dependency injection (`AppContainer` in `backend/app/api/dependencies.py`), and bounded semaphores for CPU chat/ingestion.
- **PostgreSQL transactions & migrations:** Versioned SQL migrations (`001`–`015`) run transactionally so schema updates are repeatable and non-destructive.
- **Docker Compose:** Orchestrates 3 containers (`rag_pgvector`, `rag_backend`, `rag_frontend`) plus 2 persistent volumes (`pgdata`, `hf_cache`). `rag_frontend` runs Nginx to serve the compiled React SPA and reverse-proxy `/api` & `/health` to `rag_backend`.
- **Health checks:** `/health/live` (process alive) vs `/health/ready` (DB + restricted role + Ollama reachability; returns HTTP `503` if DB/runtime role is degraded).
- **CI vs CD:** `.github/workflows/ci-eval.yml` automates checks (Docker Compose config validation, regression tests). This project intentionally stays local-first with no cloud CD pipeline required.

