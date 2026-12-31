# Security Architecture — Enterprise Agentic RAG Platform

## Defense-in-Depth Layers

```mermaid
flowchart TD
    U[User / Client] -->|JWT Bearer Token| A[1. Auth Provider: Local JWT / Entra ID]
    A -->|Verified Subject & Claims| B[2. Principal & Tenant Membership Resolver]
    B -->|SecurityContext| C[3. Centralized RBAC Engine]
    C -->|Permission Checked| D[4. Document-Level ACL Resolver]
    D -->|Authorized doc IDs + SET LOCAL context| E[5. PostgreSQL RLS + Restricted Runtime Role]
    E -->|Authorized Chunks ONLY| F[6. Hybrid Retrieval: Dense / BM25 / RRF / Rerank]
    F -->|Authorized Evidence ONLY| G[7. LangGraph StateGraph + Owner-Bound Checkpoints]
    G -->|Authorized Prompt + Citations| H[8. Local Ollama Inference]
    B --> I[9. Append-Oriented Security Audit Log]
    C --> I
    D --> I
```

## Trust Boundaries

| Boundary | Untrusted Input | Trusted Control |
|---|---|---|
| Client -> Auth | Raw Bearer token, client-supplied `tenant_id`, `thread_id`, `document_id` | Cryptographic JWT verification (signature, exp, iss, aud, alg whitelist) |
| Auth -> Application | Verified token claims (`sub`, `tid`, `iss`, `aud`) | Local DB mapping to active user, active tenant membership, roles & permissions |
| Application -> Retrieval | User query (may contain prompt injection), rewritten query | Immutable `SecurityContext` bound before dense, BM25, RRF, and reranking |
| Application -> PostgreSQL | Parameterized queries from runtime role | Non-superuser `rag_runtime` role (`NOBYPASSRLS`) + `FORCE ROW LEVEL SECURITY` + transaction-local `SET LOCAL` |
| Retrieval -> LangGraph / LLM | Retrieved document text (untrusted data) | Revalidated ACLs before generation & citation emission; prompt delimiters |
| Secret Provider -> Runtime | Environment / Key Vault secrets | Never logged, never committed, optional Azure Key Vault provider |

## Trusted `SecurityContext`
Constructed strictly inside the authentication/resolution layer from verified credentials and active database records — never accepted verbatim from client payloads:
- `user_id` (UUID/stable string)
- `tenant_id` (verified active workspace membership)
- `roles` (tenant-scoped role names)
- `permissions` (resolved granular permission set)
- `auth_provider` (`"local_jwt"` | `"entra_id"`)
- `correlation_id` (request tracing ID)
- `is_active` (must be `True`)

## Fail-Closed Principle
Missing, expired, forged, untrusted-tenant, or disabled credentials/memberships raise typed `AuthenticationError` / `AuthorizationError` (`HTTP 401` / `403` mapping for Phase 7 FastAPI) before any document, chunk, embedding, metadata, citation, or LLM call is accessed.

