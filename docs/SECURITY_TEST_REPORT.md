# Phase 6 Security Test Report

All adversarial, RLS, spy, and live E2E security tests are in [test_phase6_security.py](file:///d:/InDevelopementRagProject/backend/tests/test_phase6_security.py).

## Verified Scenarios (`5/5 passed in 74.50s`)
- **Local JWT auth:** Disabled-by-default fail-closed, valid HS256 token, missing/malformed token, wrong signature, expired token, wrong issuer, wrong audience.
- **Entra ID RS256 auth (mocked JWKS):** Valid token, untrusted directory `tid`, unknown `kid`, raw ID token rejection.
- **Passwords, secrets, RBAC & audit privacy:** bcrypt hashing/verification, missing env secret fails closed, insecure Key Vault HTTP URL rejected, reader denied ingest/ACL, auditor denied content read/query, self-escalation & cross-tenant role assignment blocked, sensitive audit keys redacted.
- **Real PostgreSQL RLS (`SET LOCAL ROLE rag_runtime`, `NOBYPASSRLS`):**
  - Missing context → 0 rows (`documents`, `chunks`).
  - General employee sees only `handbook.txt` (restricted HR doc & Tenant B doc hidden).
  - HR reader sees `handbook.txt` + `hr_compensation.txt` via `group:grp-hr`.
  - Cross-tenant `INSERT` blocked by RLS `WITH CHECK`.
  - `DELETE` on `security_audit_events` blocked for `rag_runtime` (append-only).
  - Reranker spy saw **0** restricted chunks during employee's prompt-injection query.
  - ACL revocation immediately removed access and invalidated BM25 cache.
  - Thread ownership mismatch and unauthorized metadata lookups denied without leaking existence.
- **Live local Ollama E2E (`llama3:latest`):**
  - HR-authorized user → `answered` with `185000 EUR`.
  - General employee → `insufficient_evidence`, `retrieved_doc_ids=[]`, zero leaked text.

## Not Executed (Cloud Dependencies Unavailable Locally)
- Live Microsoft Entra ID OIDC/JWKS endpoint verification.
- Live Azure Key Vault secret retrieval.

