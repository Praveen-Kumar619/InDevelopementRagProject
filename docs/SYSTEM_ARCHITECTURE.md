# System Architecture & Diagrams

All diagrams in this document are derived directly from the active repository implementation (`backend/app/`, `frontend/src/`, `docker-compose.yml`, and PostgreSQL migrations `001`–`015`). No cloud-only or unimplemented components are included.

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph HOST["Local Host Machine (Windows 11)"]
        Browser["User Browser<br/>http://127.0.0.1:5173"]
        Ollama["Ollama Service<br/>http://127.0.0.1:11434<br/>(llama3:latest)"]

        subgraph DOCKER["Docker Compose Network"]
            subgraph FE["rag_frontend (Nginx + React/Vite)"]
                Static["Compiled React SPA<br/>(TypeScript)"]
                Proxy["Nginx Reverse Proxy<br/>/api -> backend:8000<br/>/health -> backend:8000"]
            end

            subgraph BE["rag_backend (FastAPI, non-root ragapp)"]
                API["REST API Routers<br/>auth, documents, chat,<br/>conversations, admin, audit, evaluations"]
                Sec["Security Layer<br/>JWT, RBAC, Document ACLs,<br/>Candidate Authorizer"]
                Agent["LangGraph StateGraph<br/>11-node AgenticRAGService"]
                Ret["HybridRetriever<br/>BM25 + Dense + RRF + Reranker"]
                Ing["Ingestion Pipeline<br/>PDF/DOCX/TXT + OCR + Tables + Chunkers"]
                Eval["Evaluation & Benchmarking<br/>RAGAS + Deterministic + Regression"]
                Emb["LocalEmbedder<br/>all-MiniLM-L6-v2 (384d)"]
                Rer["CrossEncoderReranker<br/>ms-marco-MiniLM-L-6-v2"]
            end

            subgraph DB["rag_pgvector (PostgreSQL 17 + pgvector)"]
                Tables["Documents, Pages, Chunks,<br/>Vectors, Conversations, RBAC/ACLs,<br/>Corpus Revisions, Audit Events"]
            end

            PGVol[("pgdata Volume")]
            HFVol[("hf_cache Volume<br/>Offline HF Models")]
        end
    end

    Browser --> Static
    Browser --> Proxy
    Proxy --> API
    API --> Sec
    API --> Agent
    API --> Ing
    API --> Eval
    Agent --> Ret
    Ret --> Emb
    Ret --> Rer
    Ret --> Tables
    Ing --> Emb
    Ing --> Tables
    Sec --> Tables
    Agent -->|"host.docker.internal:11434<br/>(OLLAMA_ALLOW_REMOTE=1)"| Ollama
    BE -.-> HFVol
    DB -.-> PGVol
```

---

## 2. Document Ingestion Architecture

```mermaid
flowchart TD
    Upload["POST /api/v1/documents/upload<br/>(Authenticated document_manager / tenant_admin)"] --> Val["Validate File Type, Size & Tenant Scope"]
    Val --> Job["Create ingestion_jobs row<br/>(status: pending -> running)"]
    Job --> Load["DocumentLoaderRegistry<br/>PDFLoader / DOCXLoader / TXTLoader"]
    Load --> OCR{"Scanned PDF page<br/>or image?"}
    OCR -->|Yes| Tess["Tesseract OCR Fallback<br/>(ocr.py)"]
    OCR -->|No| Tbl["Structured Table Extraction<br/>(table_extractor.py)"]
    Tess --> Clean["Text Cleaning<br/>(text_cleaner.py, raw_text preserved)"]
    Tbl --> Clean
    Clean --> Chunk["Chunking Strategy<br/>fixed / token / recursive / semantic<br/>(preserves physical_page_number)"]
    Chunk --> Dedup{"Duplicate?<br/>(tenant_id, content_hash,<br/>model, chunk & extraction config)"}
    Dedup -->|Yes| Skip["Return existing doc metadata<br/>(NO automatic ownership transfer)"]
    Dedup -->|No| Embed["LocalEmbedder<br/>all-MiniLM-L6-v2 (384 dims)"]
    Embed --> Tx["Single PostgreSQL Transaction:<br/>1. INSERT documents + document_pages + chunks<br/>2. Trigger records document_ingestion_claims<br/>3. grant_initial_document_owner_acl()<br/>4. Trigger increments corpus_revisions<br/>5. Mark ingestion_job completed"]
    Tx -->|Failure| Rollback["Rollback Entire Transaction<br/>Mark job failed (no orphan records)"]
    Tx -->|Success| Ready["Available for Authorized<br/>BM25 & Vector Retrieval"]
```

---

## 3. Hybrid Retrieval Pipeline

```mermaid
flowchart LR
    Q["User Query<br/>+ Tenant & Profile Scope"] --> Prep["Query Prep & Scope Check"]
    Prep --> BM25["BM25 Sparse Search<br/>(rank-bm25)<br/>Revision-checked Cache"]
    Prep --> QEmb["Query Embedding<br/>(all-MiniLM-L6-v2)"]
    QEmb --> Dense["Dense Vector Search<br/>(pgvector exact cosine)<br/>1 - (embedding <=> query)"]
    BM25 --> Scope["validate_candidate_scope()<br/>(tenant, profile, auth ACLs)"]
    Dense --> Scope
    Scope --> RRF["Reciprocal Rank Fusion<br/>k=60, dedup & metadata check"]
    RRF --> Cond{"Reranking<br/>enabled?"}
    Cond -->|Yes| CE["CrossEncoderReranker<br/>ms-marco-MiniLM-L-6-v2<br/>(fallback to RRF on error)"]
    Cond -->|No| Ctx["Context Construction<br/>XML &lt;source id='S#'&gt; blocks"]
    CE --> Ctx
    Ctx --> LLM["Local Ollama<br/>(llama3:latest)"]
```

---

## 4. LangGraph Agentic Workflow (Actual 11-Node StateGraph)

Derived directly from `backend/app/agentic/graph.py`:

```mermaid
stateDiagram-v2
    [*] --> analyze_query
    analyze_query --> rewrite_query
    rewrite_query --> route_retrieval
    route_retrieval --> retrieve_evidence
    retrieve_evidence --> conditional_rerank
    conditional_rerank --> grade_evidence
    grade_evidence --> check_sufficiency

    check_sufficiency --> plan_corrective_retrieval : needs_corrective_retrieval = True
    check_sufficiency --> generate_answer : sufficient evidence

    plan_corrective_retrieval --> rewrite_query

    generate_answer --> validate_answer
    validate_answer --> plan_corrective_retrieval : recovery_route = plan_corrective_retrieval
    validate_answer --> generate_answer : recovery_route = generate_answer / needs_regeneration
    validate_answer --> finalize : valid or budget exhausted / safe abstention
    finalize --> [*]
```

### `fast_local` vs `fully_verified` Execution Profiles

| Capability | `fast_local` (default) | `fully_verified` |
|---|---|---|
| Query analysis & adaptive routing | Heuristic / deterministic | Heuristic / deterministic (or configured policy) |
| Retrieval, RRF & conditional reranking | Full pipeline | Full pipeline |
| Evidence relevance grading (`grade_evidence`) | Deterministic heuristic (`RAG_ENABLE_LLM_GRADING=0`) | LLM-assisted grading (`RAG_ENABLE_LLM_GRADING=1`) |
| Grounding verification (`validate_answer`) | Deterministic citation, abstention & coverage checks (`RAG_ENABLE_LLM_GROUNDING=0`) | Deterministic checks + LLM grounding check (`RAG_ENABLE_LLM_GROUNDING=1`) |
| Corrective retrieval loop | Bounded by `max_retrieval_rounds` & `max_wall_clock_seconds` | Same bounded budgets |
| Local CPU latency profile | Practical for interactive demo | Higher latency due to extra LLM calls |

---

## 5. Security & Authorization Architecture

```mermaid
flowchart TB
    Req["HTTP Request<br/>Authorization: Bearer JWT"] --> Auth["LocalJWTAuthProvider<br/>Verify signature, issuer, audience, exp"]
    Auth --> Ctx["SecurityContext<br/>user_id, tenant_id, roles, permissions, group_ids"]
    Ctx --> Roles{"Endpoint DB Role Selection"}

    Roles -->|"Login password check"| AuthRole["rag_auth_login<br/>(narrow credential verification only)"]
    Roles -->|"RBAC / Groups / ACL mutations"| AdminRole["rag_admin_login<br/>(admin operations only)"]
    Roles -->|"Documents / Retrieval / Chat"| AppRole["rag_app_login<br/>(restricted runtime under RLS)"]

    AppRole --> RLS["PostgreSQL RLS Policies<br/>SET LOCAL session context<br/>Explicit SELECT/INSERT/UPDATE/DELETE<br/>(FORCE ROW LEVEL SECURITY)"]
    RLS --> Authz["Candidate Authorizer<br/>Revalidates doc_id + doc_version at:<br/>- retrieval<br/>- reranking<br/>- grading<br/>- generation<br/>- validation<br/>- final response & history restore"]
    Authz --> Own["Migration 015 Ownership Closure<br/>Creation trigger records document_ingestion_claims<br/>Blocks claiming pre-existing or ACL-empty docs"]
    Authz --> Audit["security_audit_events<br/>(access, admin, denied & auth events)"]
```

---

## 6. Database Entity-Relationship Diagram

Derived from `backend/app/storage/schema.sql` and migrations `002`–`015` (key relationships; non-essential columns omitted for readability):

```mermaid
erDiagram
    TENANTS ||--o{ TENANT_MEMBERSHIPS : has
    USERS ||--o{ TENANT_MEMBERSHIPS : joins
    USERS ||--o{ EXTERNAL_IDENTITIES : links
    TENANT_MEMBERSHIPS ||--o{ MEMBERSHIP_ROLES : assigned
    ROLES ||--o{ MEMBERSHIP_ROLES : grants
    ROLES ||--o{ ROLE_PERMISSIONS : includes
    PERMISSIONS ||--o{ ROLE_PERMISSIONS : defines
    TENANTS ||--o{ GROUPS : owns
    GROUPS ||--o{ GROUP_MEMBERSHIPS : contains
    USERS ||--o{ GROUP_MEMBERSHIPS : member_of

    TENANTS ||--o{ DOCUMENTS : scopes
    DOCUMENTS ||--o{ DOCUMENT_PAGES : has_units
    DOCUMENT_PAGES ||--o{ CHUNKS : split_into
    DOCUMENTS ||--o{ DOCUMENT_ACLS : governed_by
    DOCUMENTS ||--o| DOCUMENT_INGESTION_CLAIMS : provenance
    INGESTION_JOBS ||--o{ DOCUMENT_INGESTION_CLAIMS : created_by

    TENANTS ||--o{ CONVERSATIONS : owns
    USERS ||--o{ CONVERSATIONS : starts
    CONVERSATIONS ||--o{ CONVERSATION_MESSAGES : contains
    CONVERSATION_MESSAGES ||--o{ MESSAGE_CITATIONS : cites
    CONVERSATION_MESSAGES ||--o{ MESSAGE_EVIDENCE_RESOURCES : influenced_by

    TENANTS ||--o{ CORPUS_REVISIONS : tracks
    TENANTS ||--o{ SECURITY_AUDIT_EVENTS : logs
```

Additional standalone table: `schema_migrations` tracks applied versioned SQL migrations (`002_milestone_6_1_integrity` through `015_phase_9_trusted_doc_claims`).

---

## 7. Self-Hosted Docker Deployment Architecture

```mermaid
flowchart LR
    User["Local User<br/>127.0.0.1:5173"] --> FE["rag_frontend<br/>nginx:1.27-alpine (~74 MB)<br/>Port 127.0.0.1:5173 -> 80"]
    FE -->|"/api/* & /health/*"| BE["rag_backend<br/>Python 3.13 + CPU PyTorch + Tesseract (~3.39 GB)<br/>Port 127.0.0.1:8000 -> 8000<br/>User: ragapp (non-root)"]
    BE -->|"APP/AUTH/ADMIN_DATABASE_URL_DOCKER"| PG["rag_pgvector<br/>pgvector/pgvector:pg17 (SHA-pinned)<br/>Port 127.0.0.1:5432 -> 5432"]
    BE -->|"host.docker.internal:11434"| OL["Host Ollama<br/>Port 127.0.0.1:11434<br/>llama3:latest"]
    PG --- PGV[("Volume: pgdata")]
    BE --- HFV[("Volume: hf_cache<br/>(RAG_OFFLINE_MODELS=1)")]
```

All published ports bind strictly to `127.0.0.1`. No cloud infrastructure or external inference APIs are required.

