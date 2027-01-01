# Interview Preparation & Resume Positioning

All talking points, resume bullets, and answers below are strictly grounded in the **actual implemented code and verified artifacts** of this repository.

---

## 1. Project Introductions

### 30-Second Elevator Pitch
> "I built a self-hosted Enterprise Agentic RAG Platform that runs entirely locally using FastAPI, React, PostgreSQL with pgvector, LangGraph, and Ollama. It combines BM25, dense vector search, Reciprocal Rank Fusion, and cross-encoder reranking with fine-grained security — JWT, RBAC, document-level ACLs, and PostgreSQL Row-Level Security — so users only ever get grounded, page-cited answers from documents they're authorized to read."

### 1-Minute Explanation
> "Standard document chatbots fail in enterprise settings for two reasons: pure vector search misses exact IDs like policy codes, and basic pipelines ignore document permissions and hallucinate without citations. My platform solves both. On ingestion, PDFs, DOCX, and TXT files are parsed (with Tesseract OCR and table extraction), chunked with physical page provenance, embedded locally using `all-MiniLM-L6-v2`, and committed atomically into PostgreSQL/pgvector. At query time, a LangGraph `StateGraph` orchestrates hybrid retrieval (BM25 + pgvector + RRF + conditional cross-encoder reranking), grounded generation via local Ollama (`llama3:latest`), and citation/abstention validation. Security is enforced in depth with 3 separated PostgreSQL login roles, RLS policies, and authorization revalidation before returning answers or restoring conversation history."

### 3-Minute Technical Walkthrough
Cover in order:
1. **Ingestion** (`pdf_loader.py`, `chunkers.py`, `pgvector_store.py`) — physical page provenance, content-hash dedup, atomic ownership trigger (migration `015`).
2. **Retrieval** (`bm25_search.py`, `fusion.py`, `reranker.py`) — revision-checked BM25 caching (`corpus_revisions`), exact pgvector cosine search, RRF (`k=60`), conditional cross-encoder reranking.
3. **Agentic layer** (`agentic/graph.py`) — 11-node LangGraph `StateGraph`, `fast_local` vs `fully_verified` profiles, bounded retries, persistent follow-up history.
4. **Security** (`security/secure_rag.py`, RLS migrations `008`–`015`) — JWT + RBAC + ACL + RLS + `rag_app_login` / `rag_auth_login` / `rag_admin_login`.
5. **Measured results & honesty** — Phase 8.1 50-doc benchmark (`bm25` `MRR@10=0.9242` in `9.72 ms`, `hybrid` `0.8470`, `hybrid_rerank` `0.9242` in `532.09 ms`) and honest caveats (small synthetic corpus, CPU inference).

### 5-Minute Architecture Walkthrough
Walk through the diagrams in [docs/SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md): High-level Docker topology → Ingestion transaction → Hybrid retrieval pipeline → 11-node LangGraph graph → 5-layer security model → PostgreSQL ER schema.

---

## 2. Resume-Ready Bullet Points (Evidence-Based Only)

### AI/ML Engineering Focus
- Built a self-hosted **Enterprise Agentic RAG Platform** combining BM25, pgvector dense retrieval (`all-MiniLM-L6-v2`, 384d), Reciprocal Rank Fusion (`k=60`), and lazy cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) with local Ollama inference (`llama3:latest`).
- Designed a **11-node LangGraph `StateGraph`** supporting query rewriting, adaptive retrieval routing, bounded corrective retries, citation/abstention validation, and authorized multi-turn memory restoration.
- Evaluated retrieval across a **50-document synthetic corpus (33 answerable queries)**, achieving `Recall@5=1.00` and `MRR@10=0.9242` with BM25 (`9.72 ms` mean) and hybrid+reranking (`532.09 ms` mean), improving over dense-only retrieval (`MRR@10=0.6442`).
- Implemented **RAGAS evaluation** (faithfulness, answer relevancy, context precision, context recall) with deterministic metrics, dataset manifest validation, and a regression-gate CLI integrated into GitHub Actions.

### Generative AI Focus
- Engineered a **local-first RAG pipeline** with XML-delimited `<source>` grounding, physical PDF page-level citations, fail-closed abstention handling, and zero mandatory paid APIs.
- Built genuine **LangChain** adapters (`BaseRetriever`, `BaseChatModel`) over a custom hybrid retrieval and privacy-hardened loopback Ollama client while retaining full control over fusion, reranking, and authorization.
- Orchestrated stateful **LangGraph** workflows with configurable `fast_local` (deterministic grading/grounding) and `fully_verified` (LLM-assisted) execution profiles to balance CPU latency and verification depth.
- Implemented multi-format ingestion (PDF, DOCX, TXT) with **Tesseract OCR fallback**, structured table extraction, and 4 configurable chunking strategies (`fixed`, `token`, `recursive`, `semantic`).

### Backend & System Engineering Focus
- Developed a **multi-tenant FastAPI + PostgreSQL 17/pgvector** backend with 15 versioned transactional migrations, atomic document ingestion, background job tracking, and a React/TypeScript frontend served via Nginx.
- Implemented **defense-in-depth authorization**: local JWT (`bcrypt`), RBAC, document-version ACLs, PostgreSQL **Row-Level Security (`FORCE ROW LEVEL SECURITY`)**, and 3 separated DB login roles (`rag_app_login`, `rag_auth_login`, `rag_admin_login`).
- Closed a subtle ownership-claim flaw via a **PostgreSQL creation-transaction trigger** (migration `015`) binding initial ACL assignment strictly to the creating ingestion job, and added trigger-based `corpus_revisions` for transactional BM25 cache invalidation.
- Containerized the stack with **Docker Compose** (persistent `pgdata` and offline `hf_cache` volumes), non-root backend execution, honest `/health/ready` probing, and restore-tested `pg_dump` backups.

### Balanced Software Engineering Focus
- Architected and locally deployed a full-stack **Enterprise Agentic RAG Platform** (Python/FastAPI, React/TypeScript, PostgreSQL/pgvector, Docker Compose, Nginx) with zero paid cloud dependencies.
- Built **hybrid retrieval** (BM25 + dense vectors + RRF + cross-encoder reranking) orchestrated by **LangGraph** with grounded page-level citations, follow-up memory, and safe abstention.
- Enforced **multi-tenant document security** using JWT auth, RBAC, ACLs, PostgreSQL RLS, 3 least-privilege DB roles, and authorization revalidation before returning answers or restoring chat history.
- Benchmarked ingestion (`50/50` docs, `0` failures, `52.75 s` incl. model load) and retrieval ablations (`Recall@5=1.00`, `MRR@10=0.9242`), documenting latency trade-offs and limitations transparently.

---

## 3. Technical Interview Questions & Answers (60 Project-Specific Q&As)

### A. RAG Fundamentals (Q1–Q6)
1. **What problem does RAG solve?** Gives an LLM access to private, changing enterprise knowledge at query time with citations, without retraining weights.
2. **Why not fine-tune instead of using RAG?** Fine-tuning doesn't easily enforce per-user document ACLs, instant deletion, or exact page citations; RAG handles all three natively.
3. **What are the two main failure modes of RAG?** Retrieval failure (missing the right chunk) and generation failure (ignoring, misreading, or hallucinating beyond the retrieved context).
4. **How does your system handle unsupported questions?** When retrieval is empty or grounding fails, it returns `INSUFFICIENT_EVIDENCE` with cleared citations instead of guessing.
5. **Can RAG guarantee zero hallucinations?** No. Grounding prompts, citation validation, and abstention reduce risk, but cannot mathematically eliminate model misinterpretation.
6. **Why preserve `raw_text` during cleaning?** Reversibility and auditing — if normalization ever introduces an artifact, the original extracted text isn't lost.

### B. Document Ingestion & Chunking (Q7–Q13)
7. **Which file formats are supported?** PDF (PyMuPDF), DOCX (`python-docx`), and TXT (strict UTF-8).
8. **How are scanned PDFs handled?** `PDFLoader` triggers local Tesseract OCR (`ocr.py`) fallback when a page lacks embedded text.
9. **How do you prevent duplicate text from PDF tables?** `table_extractor.py` extracts structured tables and excludes overlapping bounding boxes from plain text extraction.
10. **Why separate `unit_index` from `physical_page_number`?** A PDF page with a table produces multiple logical source units; separating them ensures table chunks on page 1 still cite **Page 1**.
11. **Which chunking strategies exist?** `fixed`, `token` (aligned to `all-MiniLM-L6-v2`'s 256-token max), `recursive`, and `semantic`.
12. **Why is chunk overlap needed?** Prevents splitting a fact from its subject or condition at chunk boundaries.
13. **How do you deduplicate repeated uploads?** Per-tenant unique index on content hash + model/revision + chunking config + extraction config (without transferring ownership to a duplicate uploader).

### C. Embeddings & Dense Retrieval (Q14–Q19)
14. **Which embedding model do you use?** `sentence-transformers/all-MiniLM-L6-v2` (384 dims, 256-token max, CPU-friendly, Apache-2.0).
15. **What is cosine similarity?** Measures the angle between two vectors: `dot(a, b) / (||a|| * ||b||)`. For unit-normalized vectors, it's just the dot product.
16. **How does pgvector execute search here?** Exact cosine distance: `1 - (embedding <=> query)`.
17. **Are you using HNSW or IVFFlat?** No — exact search is currently used. ANN indexing is deferred until larger-corpus recall-vs-latency benchmarks justify it.
18. **Why store `model_revision` with embeddings?** Mixing embeddings from different model snapshots silently corrupts similarity rankings; our code rejects mismatched/unknown revisions.
19. **What happens if a chunk exceeds 256 tokens?** Strict pre-encoding checks reject silent truncation (`TokenLimitExceededError`), and token-aware chunking avoids it by design.

### D. BM25, Hybrid & RRF (Q20–Q27)
20. **How does BM25 work?** Lexical ranking combining term frequency (with `k1` saturation), inverse document frequency (rarity), and document length normalization (`b`).
21. **Why add BM25 when you already have dense search?** Dense embeddings miss exact codes, acronyms, and IDs (`HR-100`, `FIDO2`, `SEV-1`). BM25 matches them directly.
22. **Why did BM25 match `hybrid_rerank` in Phase 8.1?** The synthetic 50-doc corpus is identifier-heavy, favoring lexical matching. On Phase 5's mixed 14-doc set, `hybrid_rerank` beat BM25 (`0.9821` vs `0.9357`).
23. **How do you keep an in-memory BM25 index fresh?** PostgreSQL triggers increment `corpus_revisions` transactionally on `documents`/`chunks` changes; `BM25IndexManager` checks the revision before serving cached results.
24. **Why not just add BM25 and cosine scores?** Their scales are incomparable (BM25 is unbounded; cosine is `[-1, 1]`).
25. **How does Reciprocal Rank Fusion work?** Sums `1 / (k + rank)` across ranked lists (`k=60`), rewarding items ranked highly by *multiple* retrievers.
26. **How did you harden RRF?** Deduplicates repeated `chunk_id`s per list and rejects conflicting tenant/document/version/profile metadata.
27. **Why did `hybrid` RRF fall between BM25 and dense in Phase 8.1?** Because `dense` ranked several queries poorly (`0.6442`), blending it equally with strong BM25 (`0.9242`) pulled RRF to `0.8470` before reranking corrected the order.

### E. Cross-Encoder Reranking (Q28–Q32)
28. **Bi-encoder vs cross-encoder?** Bi-encoder embeds query and doc separately (fast); cross-encoder scores `[query, doc]` jointly with full cross-attention (more accurate, much slower).
29. **Which reranker model do you use?** `cross-encoder/ms-marco-MiniLM-L-6-v2` (loaded lazily and thread-safely).
30. **Why rerank only top candidates?** Running a cross-encoder over every chunk in PostgreSQL is too slow on CPU.
31. **What if the reranker fails?** Fail-safe fallback returns the validated RRF order and sets `fallback_used=True`.
32. **Why accept `532 ms` latency for reranking?** You only pay it conditionally when needed — on ambiguous/multi-part queries or when accuracy outweighs interactive latency.

### F. LangChain & LangGraph (Q33–Q41)
33. **Where exactly is LangChain used?** `EnterpriseLangChainRetriever` (`BaseRetriever`) and `LocalOllamaChatModel` (`BaseChatModel`). Retrieval math, storage, and security are custom-built.
34. **Why use LangGraph over a fixed chain?** Conditional edges allow adaptive routing, bounded corrective retrieval loops, regeneration, and explicit state tracing.
35. **Name key nodes in your LangGraph `StateGraph`.** `analyze_query`, `rewrite_query`, `route_retrieval`, `retrieve_evidence`, `conditional_rerank`, `grade_evidence`, `check_sufficiency`, `plan_corrective_retrieval`, `generate_answer`, `validate_answer`, `finalize` (11 nodes).
36. **Which steps are LLM calls vs deterministic?** In `fast_local`, only `generate_answer` calls the LLM; routing, grading, sufficiency, citation checks, and security checks are deterministic.
37. **How do you stop infinite retry loops?** Explicit budgets: `max_retrieval_rounds` and `max_wall_clock_seconds`.
38. **What does `fully_verified` add?** Enables optional LLM-based evidence grading and grounding verification at higher CPU latency.
39. **How does follow-up memory work?** Turns are saved in PostgreSQL (`conversations`, `conversation_messages`) and re-authorized against current ACLs before restoring into a new graph invocation.
40. **Why store `message_evidence_resources` separately from citations?** Even non-cited retrieved chunks may influence an answer; tracking all contributing resources ensures revocation suppresses the entire turn safely.
41. **Does an agentic graph always retry?** No — simple queries complete in one pass.

### G. Evaluation & RAGAS (Q42–Q48)
42. **Difference between Hit@K, Recall@K, MRR, and nDCG?** Hit@K = at least one relevant found; Recall@K = fraction of relevant found; MRR = average `1/rank` of first relevant; nDCG = position-weighted graded relevance.
43. **What are the 4 RAGAS metrics?** Faithfulness, Answer Relevancy, Context Precision, Context Recall.
44. **What is the shared-model bias caveat?** Phase 5/5.1 used the same local `llama3:latest` model for both answering and RAGAS judging; an independent judge is preferable.
45. **How does the regression checker handle bad artifacts?** Validates dataset manifest hash, sample counts, and metric bounds; exits `0` (pass), `1` (regression), or `2` (invalid/incompatible).
46. **Did full Agentic RAG beat fixed hybrid+rerank in Phase 5?** No — on the 6-question run (with LLM grading disabled), `B_hybrid_rerank_rag` got `5/5` complete vs `3/5` for `D_full_agentic`. We documented that honestly rather than hiding it.
47. **What happened in Phase 5.1's 4-metric smoke run?** On 3 questions (`2` answerable, `1` unsupported), `B_hybrid_rerank_rag` scored `faithfulness=1.00`, `context_precision=1.00`, `context_recall=1.00`, `answer_relevancy=0.7758`.
48. **What benchmark is still pending?** Fresh conventional-vs-Agentic + 4-metric RAGAS run on the 50-doc Phase 8.1 corpus.

### H. Security, Database & Deployment (Q49–Q60)
49. **Authentication vs authorization?** Authentication verifies identity (JWT + `bcrypt`); authorization verifies permissions (RBAC + ACL + RLS).
50. **Why separate `rag_app_login`, `rag_auth_login`, and `rag_admin_login`?** Principle of least privilege: runtime queries never have admin or password-hash-reading privileges.
51. **Why use PostgreSQL RLS if FastAPI already checks permissions?** Defense in depth against bugs or forgotten `WHERE` clauses.
52. **What bug did migration 009 fix?** Migration 008 had permissive `FOR ALL` tenant policies combined via `OR` with `SELECT` ACL policies, weakening read isolation. Migration 009 split them into explicit operation-specific policies.
53. **What bug did migration 015 fix?** Prevented an unauthorized uploader from claiming an existing ACL-empty document by recording `document_ingestion_claims` inside the document creation transaction trigger.
54. **What happens when a user's document ACL is revoked?** Both future retrievals and restored conversation turns referencing that document version are blocked/excluded.
55. **How does Ollama stay private inside Docker?** No cloud APIs; `rag_backend` calls host Ollama at `host.docker.internal:11434` (explicit opt-in `OLLAMA_ALLOW_REMOTE=1` in Compose while default `OllamaClient` stays loopback-only).
56. **What is the role of Nginx?** Serves the compiled React SPA and reverse-proxies `/api/*` and `/health/*` to `rag_backend:8000`.
57. **Difference between `/health/live` and `/health/ready`?** `/live` checks process uptime; `/ready` verifies DB, restricted runtime role, and Ollama reachability (returns HTTP `503` if DB/role fails).
58. **Why is the backend image 3.39 GB?** CPU-only PyTorch, `sentence-transformers`, Tesseract OCR, and Python scientific dependencies.
59. **How would this scale to 5,000+ or 100,000+ docs?** Add `psycopg_pool` connection pooling, HNSW/IVFFlat pgvector indexes, async ingestion workers, distributed rate limiting, and horizontal FastAPI replicas behind TLS.
60. **What changes are needed before exposing this publicly?** TLS/HTTPS termination, managed secrets vault, distributed rate limiting, independent security penetration testing, structured observability/monitoring, and backup automation.

---

## 4. Challenging Questions (Honest Engineering Answers)

- **"Why build this instead of using a managed RAG API?"** To deeply understand retrieval math, authorization boundaries, and failure modes firsthand — and to preserve full privacy and zero recurring API cost.
- **"How did AI coding assistance contribute to this project?"** AI coding assistance accelerated implementation, testing, and documentation, while I drove requirements, environment setup, verification, manual browser testing, architectural trade-offs, and debugging — and I study the codebase using the walkthrough and learning guide so I can explain and modify every core module independently.
- **"Can your benchmark prove production scalability?"** No. Our 50-doc synthetic corpus measures component correctness and local CPU trade-offs; it does not prove thousands-of-QPS production capacity.

---

## 5. Knowledge Self-Assessment Checklist

For each topic below, verify you can **explain it**, **locate it in code**, and **discuss one trade-off**:

- [ ] PDF/DOCX/TXT ingestion + OCR + physical page provenance
- [ ] Token-aware vs fixed vs recursive vs semantic chunking
- [ ] Cosine similarity math + pgvector exact search
- [ ] BM25 formula + transactional `corpus_revisions` invalidation
- [ ] RRF formula + rank-based vs score-based fusion
- [ ] Bi-encoder vs cross-encoder reranking trade-off
- [ ] Exact LangChain touchpoints vs custom code
- [ ] 11-node LangGraph `StateGraph` + `fast_local` vs `fully_verified`
- [ ] Retrieval metrics (Hit, Recall, MRR, nDCG) + RAGAS 4 metrics + caveats
- [ ] JWT, RBAC, ACLs, PostgreSQL RLS, 3 DB login roles & migration `015`
- [ ] Docker Compose topology, `hf_cache` offline loading, `/health/ready`

