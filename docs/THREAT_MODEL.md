# Threat Model — Enterprise Agentic RAG Platform (Phase 6)

| Threat | Impact | Mitigation Implemented | Residual Risk / Notes |
|---|---|---|---|
| **Cross-tenant data leakage** | High | Composite `(tenant_id, ...)` PK/FKs + `SecurityContext` + PostgreSQL RLS (`FORCE ROW LEVEL SECURITY`) with `app.tenant_id` | Application-enforced checks alone are no longer the sole barrier |
| **Unauthorized document access (within tenant)** | High | Default-restricted `document_acls` + RLS policies on `documents`, `document_pages`, `chunks` | Explicit grant required via user, group, or `tenant_wide` |
| **Horizontal privilege escalation / IDOR** | High | Every lookup checks `tenant_id` + ACL + owner on documents and conversation threads | Avoids leaking existence of unauthorized resources |
| **Vertical privilege escalation** | High | Centralized RBAC permission engine (`default deny`); prevents self-escalation & cross-tenant role grants | No scattered role-name string checks |
| **Forged / expired JWTs** | High | `PyJWT` with explicit algorithm allowlist (`HS256` local / `RS256` Entra), strict `exp`, `iss`, `aud`, `sub` validation | Signing secrets loaded via `SecretProvider`, never hardcoded |
| **Confused Entra ID token vs API access token** | Medium | Explicit `tid` + `aud` + `iss` + claim checks; external identity mapped via stable `(provider, external_subject)` | Live Azure Entra testing pending cloud registration |
| **Permission bypass via retrieval / reranker** | High | Dense SQL runs under RLS; BM25 filtered/scoped to authorized doc IDs *before* indexing/search; reranker receives only authorized chunks | Tested with higher-scoring unauthorized adversarial fixtures |
| **Permission bypass via citations / metadata** | Medium | Citation & metadata lookup re-verify ACLs under `SecurityContext` | Titles/filenames never returned for unauthorized docs |
| **Stale permission cache after revocation** | High | Permission-aware BM25 keys include ACL fingerprint / authorized doc set; pre-generation ACL revalidation | Instant revocation on next check; in-flight LLM calls cannot be undone |
| **Conversation checkpoint leakage** | High | Threads bound to `(tenant_id, user_id, retrieval_profile)`; SHA-256 keys; other users rejected | Process-local `InMemorySaver` (persistent encrypted store deferred) |
| **Prompt injection bypassing ACLs** | High | LLM never holds DB credentials or ACL control; `SecurityContext` is immutable outside prompt | Prompt injection cannot expand retrieval scope |
| **SQL injection** | High | Strict parameterized SQL (`psycopg` `%s`), no dynamic user SQL, restricted `rag_runtime` role | Transaction-local settings do not protect against arbitrary SQL by DB role owner |
| **Secret exposure / sensitive logging** | High | `.env` gitignored, `SecretProvider` abstraction, audit logs omit passwords/JWTs/raw doc content | Optional Azure Key Vault documented for Phase 8 |
| **Database role misconfiguration** | High | Separate migration owner role vs restricted `rag_runtime` (`NOSUPERUSER`, `NOBYPASSRLS`) | Tested directly connected as `rag_runtime` |
| **External LLM data exfiltration** | Medium | Default local-only Ollama (`127.0.0.1`), redirect/proxy blocked; authorization != external sharing consent | Future external providers require explicit opt-in policy |

