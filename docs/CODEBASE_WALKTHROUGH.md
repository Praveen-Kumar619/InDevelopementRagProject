# Codebase Walkthrough

This document maps the actual repository layout and traces the two most important runtime flows so you can read, debug, and explain the implementation independently.

---

## 1. Repository Map

```text
InDevelopementRagProject/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI app factory, CORS, router registration
│   │   ├── core/
│   │   │   ├── config.py                # AppSettings loaded strictly from env vars
│   │   │   ├── bootstrap.py             # 3-role DB provisioning + local demo users CLI
│   │   │   └── prepare_models.py        # One-time HF model cache initializer
│   │   ├── ingestion/
│   │   │   ├── document_loader.py       # DocumentLoaderRegistry, SourceUnit/Location
│   │   │   ├── pdf_loader.py            # PyMuPDF loader + OCR fallback + physical pages
│   │   │   ├── docx_loader.py           # python-docx document-order loader
│   │   │   ├── txt_loader.py            # Strict UTF-8 line-range loader
│   │   │   ├── ocr.py                   # Tesseract OCR wrapper
│   │   │   ├── table_extractor.py       # PDF/DOCX structured table extraction
│   │   │   ├── text_cleaner.py          # Reversible normalization (raw_text kept)
│   │   │   ├── chunkers.py              # fixed / token / recursive / semantic chunkers
│   │   │   └── batch_service.py         # Directory ingestion helper
│   │   ├── embeddings/
│   │   │   └── embedder.py              # LocalEmbedder (all-MiniLM-L6-v2, offline mode)
│   │   ├── storage/
│   │   │   ├── schema.sql               # Base schema
│   │   │   ├── migrations.py            # Versioned transactional migrations 002–015
│   │   │   └── pgvector_store.py        # PgVectorStore, atomic ingest, exact cosine search
│   │   ├── retrieval/
│   │   │   ├── bm25_search.py           # BM25IndexManager + revision-checked cache
│   │   │   ├── vector_search.py         # SearchResult dataclass + NumPy cosine search
│   │   │   ├── fusion.py                # Hardened Reciprocal Rank Fusion (k=60)
│   │   │   ├── reranker.py              # Thread-safe lazy CrossEncoderReranker
│   │   │   ├── hybrid_retriever.py      # HybridRetriever + RetrievalDiagnostics
│   │   │   ├── scope.py                 # Fail-closed validate_candidate_scope()
│   │   │   └── langchain_adapter.py     # EnterpriseLangChainRetriever (BaseRetriever)
│   │   ├── generation/
│   │   │   ├── ollama_client.py         # Stdlib HTTP client (loopback default + opt-in)
│   │   │   ├── langchain_ollama.py      # LocalOllamaChatModel (BaseChatModel)
│   │   │   ├── prompts.py               # Grounded <source> XML prompt + citation parsing
│   │   │   └── rag_pipeline.py          # Non-agentic baseline & CLI
│   │   ├── agentic/
│   │   │   ├── state.py                 # Typed AgenticRAGState
│   │   │   ├── config.py                # AgenticConfig & execution budgets
│   │   │   ├── routing.py               # Heuristic/fixed/LLM retrieval routing
│   │   │   ├── nodes.py                 # AgenticNodes (11 graph node implementations)
│   │   │   ├── graph.py                 # build_agentic_rag_graph() (LangGraph StateGraph)
│   │   │   ├── validation.py            # Citation, coverage & grounding verification
│   │   │   └── service.py               # AgenticRAGService + history restore
│   │   ├── security/
│   │   │   ├── context.py               # SecurityContext, Role, Permission definitions
│   │   │   ├── auth.py                  # LocalJWTAuthProvider (PyJWT)
│   │   │   ├── passwords.py             # bcrypt hashing/verification
│   │   │   ├── repository.py            # SecurityRepository, RLS helpers, role checks
│   │   │   ├── secure_rag.py            # SecureHybridRetriever + SecureAgenticRAGService
│   │   │   └── audit.py                 # Audit logging helpers
│   │   ├── evaluation/                  # RAGAS, deterministic metrics, regression CLI
│   │   ├── benchmarking/                # Phase 8/8.1 corpus, metrics, runner
│   │   └── api/
│   │       ├── dependencies.py          # AppContainer, DB role openers, login limiter
│   │       ├── schemas.py               # Pydantic request/response contracts
│   │       └── routers/                 # auth, documents, chat, conversations, admin, audit, evaluations, health
│   └── tests/                           # Unit, integration, postgres, ollama, security tests
├── frontend/
│   ├── nginx.conf                       # Reverse proxy (/api, /health -> backend:8000)
│   └── src/
│       ├── api.ts                       # Typed fetch client + Bearer token handling
│       ├── auth.tsx                     # React auth context & workspace selection
│       ├── App.tsx                      # Router & layout shell
│       └── pages/                       # LoginPage, ChatPage, DocumentsPage, AdminPages
├── scripts/backup_postgres.ps1          # Non-destructive pg_dump backup script
├── .github/workflows/ci-eval.yml        # GitHub Actions CI & eval regression workflow
└── docker-compose.yml                   # postgres + backend + frontend + volumes
```

---

## 2. Trace: Real Document Upload

1. **Frontend:** `frontend/src/pages/DocumentsPage.tsx` calls `api.uploadDocument()` in `frontend/src/api.ts` → `POST /api/v1/documents/upload` (proxied by Nginx to `rag_backend:8000`).
2. **Router & Auth:** `backend/app/api/routers/documents.py` authenticates the Bearer JWT (`SecurityContext`), checks `document:ingest` permission, validates file extension/size, and acquires `ingest_semaphore`.
3. **Background job:** Creates an `ingestion_jobs` row (`pending` → `running`) and returns a job ID for polling.
4. **Extraction & cleaning:** `DocumentLoaderRegistry` selects `PDFLoader` / `DOCXLoader` / `TXTLoader` (with optional `ocr.py` and `table_extractor.py`), then `text_cleaner.py` normalizes text while keeping `raw_text`.
5. **Chunking & embedding:** `chunk_pages_with_strategy()` produces chunks retaining `physical_page_number`. `LocalEmbedder.embed_chunks()` encodes them into 384-dim vectors (checking the 256-token limit).
6. **Atomic DB transaction:** `PgVectorStore.ingest_document()` opens a transaction inserting `documents`, `document_pages`, and `chunks`.
   - PostgreSQL triggers automatically record `document_ingestion_claims` (migration `015`) and increment `corpus_revisions` (migration `007`).
   - `grant_initial_document_owner_acl()` binds ownership strictly to the creating ingestion job (duplicate files do **not** transfer ownership).
   - The `ingestion_jobs` row is marked `completed` inside the same transaction. Any error rolls everything back.

---

## 3. Trace: Real RAG Chat Question

1. **Frontend:** `frontend/src/pages/ChatPage.tsx` sends `POST /api/v1/chat` with `message`, optional `conversation_id`, and Bearer token.
2. **Router & Auth:** `backend/app/api/routers/chat.py` verifies JWT, `query:execute` permission, conversation ownership (if continuing), and acquires `chat_semaphore`.
3. **Service assembly:** `AppContainer.build_secure_agentic_service()` builds `PgVectorStore` → `SecurityRepository` → `SecureHybridRetriever` → `LocalOllamaChatModel` → `SecureAgenticRAGService`.
4. **Authorized history restoration:** Prior conversation turns are loaded from PostgreSQL; any assistant turn whose `message_evidence_resources` are no longer authorized for the user is excluded before entering graph state.
5. **LangGraph execution (`graph.py`):**
   - **Deterministic:** `analyze_query` (heuristics), `route_retrieval` (`heuristic` policy), `retrieve_evidence` (BM25 + pgvector + RRF), `conditional_rerank` (cross-encoder), `check_sufficiency` (in `fast_local`), `validate_answer` (citation tags, abstention parsing, coverage), and candidate authorization rechecks at intermediate boundaries.
   - **LLM-backed:** `generate_answer` calls `LocalOllamaChatModel` → `OllamaClient` (`http://host.docker.internal:11434/api/chat`, `llama3:latest`), plus optional `grade_evidence` / `validate_answer` LLM checks *only* when `fully_verified` profile enables them.
6. **Final authorization & persistence:** `SecureAgenticRAGService` revalidates all contributing document versions, persists `conversation_messages`, `message_citations`, and `message_evidence_resources` **only after** authorization passes, and returns the grounded response + citations + execution trace.

---

## 4. Recommended Code-Reading Order

| Stage | Files to Read | What You'll Learn |
|---|---|---|
| **1. Core Data & Ingestion** | `ingestion/pdf_loader.py` → `chunkers.py` → `embeddings/embedder.py` | How files become vectors with physical page metadata. |
| **2. Storage & Hybrid Search** | `storage/pgvector_store.py` → `retrieval/bm25_search.py` → `fusion.py` → `reranker.py` → `hybrid_retriever.py` | Exact cosine search, revision-aware BM25 caching, RRF, and reranking. |
| **3. Grounded Generation** | `generation/prompts.py` → `ollama_client.py` → `rag_pipeline.py` | XML source grounding, citation parsing, and fail-closed validation. |
| **4. LangChain & LangGraph** | `retrieval/langchain_adapter.py` → `generation/langchain_ollama.py` → `agentic/state.py` → `graph.py` → `nodes.py` | How stateful orchestration wraps our manual retrieval engine. |
| **5. Security & RLS** | `security/context.py` → `auth.py` → `repository.py` → `secure_rag.py` | JWT, RBAC, ACLs, 3 DB login roles, and revocation-safe RAG. |
| **6. API & Frontend** | `core/config.py` → `api/dependencies.py` → `api/routers/chat.py` → `frontend/src/pages/ChatPage.tsx` | End-to-end request wiring and UI citation inspection. |
| **7. Evaluation** | `evaluation/ragas_evaluator.py` → `regression.py` → `benchmarking/runner.py` | How quality metrics and regression gates are computed. |

