# Phase 6.1 Checkpoint — Critical Security Corrections & Secure LangGraph Integration

**Status:** COMPLETE (local-first verified; live Azure Entra ID & Key Vault remain `NOT EXECUTED`)
**Branch:** `phase-2-advanced-ingestion`
**Date:** 2027-01-01

## 1. Original Phase 6 Vulnerabilities & Root Causes
1. **Overly broad `FOR ALL` RLS policies (Migration 008):** `document_pages`, `chunks`, and `document_acls` had permissive `FOR ALL` policies checking only `tenant_id`. Because PostgreSQL OR-combines permissive policies, those policies undermined `FOR SELECT` document-ACL restrictions.
2. **Restricted runtime login not enforced end-to-end:** Phase 6 tests used `SET LOCAL ROLE rag_runtime` temporarily on the owner connection instead of connecting independently via a restricted `LOGIN` role (`NOBYPASSRLS`, non-owner, no `password_hash` SELECT).
3. **Separate conventional `SecureRAGService`:** Phase 6 security ran a direct-Ollama path instead of wrapping the genuine Phase 4.1 LangGraph `StateGraph` (`AgenticRAGService`).
4. **Document-version ACL gap:** `resolve_authorized_document_ids()` and `acl_cache_fingerprint()` dropped `document_version`, risking cross-version exposure when permissions differed across versions.
5. **Stale `SecurityContext` & checkpoint evidence:** Roles/groups/active status could drift after initial resolution, and prior conversation history wasn't invalidated when referenced document versions were revoked.
6. **External identity PK collision:** Migration 008 defined `PRIMARY KEY (provider, external_subject)` without `external_tenant_id`, blocking identical subjects across distinct Entra directory tenants.
7. **Evaluation CI baseline mismatch:** `.github/workflows/ci-eval.yml` still referenced legacy `docs/phase5_regression_baseline.json`.

## 2. Corrective Migrations (Non-Destructive)
- **Pre-migration backup:** `rag_db_pre_009.dump` (68,983 bytes, 119 TOC entries, verified with `pg_restore --list`).
- **`009_phase_6_1_security_hardening`:**
  - Replaced all `FOR ALL` policies on `document_pages`, `chunks`, and `document_acls` with explicit `SELECT`/`INSERT`/`UPDATE`/`DELETE` policies (18 total operation-specific policies in `pg_policies`).
  - Added `app_has_permission()` and hardened `app_doc_read_allowed()` to require active user, active tenant, active membership, DB-backed group memberships, RBAC permission, and explicit deny precedence (`SECURITY INVOKER` with safe `SET search_path`).
  - Restricted `document_acls` `SELECT`/`INSERT`/`UPDATE`/`DELETE` and `security_audit_events` `SELECT` (`audit:read`).
  - Revoked `SELECT` on `users.password_hash` from `rag_runtime` (column-level grant verified `f`).
- **`010_phase_6_1_external_identities_pk`:**
  - Verified 0 rows, 0 duplicates, and 0 dependent FKs on `public.external_identities`.
  - Transactionally normalized `external_tenant_id` (`NOT NULL DEFAULT ''`) and replaced `PRIMARY KEY (provider, external_subject)` with `PRIMARY KEY (provider, external_tenant_id, external_subject)`.
- **Data preserved:** `documents=9`, `document_pages=18`, `chunks=18`, `chunks_with_embedding=18`, `document_acls=0`.

## 3. Code Hardening
- **`backend/app/security/repository.py`:**
  - Added `get_app_database_url(strict=True)`, `verify_restricted_runtime_connection()`, `provision_runtime_login()` (using safe `psycopg.sql` identifiers/literals).
  - Wrapped `resolve_authorized_document_versions()` in `rls_transaction(self._conn, fresh)` (discovered by our own hardened `p_acls_select` policy failing closed during live `rag_runtime` testing!).
  - Added `refresh_security_context()`, `resolve_authorized_document_versions()`, tenant-consistent ACL principal validation, `set_document_acl_authorized()` (requires verified actor, blocks `document_manager` self-grants on restricted docs, audits denials), directory-tenant-aware `resolve_security_context()`, and `read_audit_events()` (`audit:read`).
- **`backend/app/security/secure_rag.py`:**
  - Updated `SecureHybridRetriever` to filter both dense and BM25 SQL by exact `(document_id, document_version)` via `unnest(%s::uuid[], %s::int[])`, fingerprint cache by versioned resources, and revalidate ACLs before reranking.
  - Updated `SecureDocumentService.get_document_metadata()` to return only the highest *authorized* version.
  - Added `SecureAgenticRetrieverAdapter` (reads `SecurityContext` from a request-scoped `ContextVar` — never stored in `AgenticRAGState` or checkpoints; exposes `get_reranker()`).
  - Added `SecureAgenticRAGService` wrapping the genuine Phase 4.1 LangGraph `StateGraph` (`AgenticRAGService`) with per-thread `(tenant_id, user_id, retrieval_profile)` ownership, stale-history sanitization on ACL revocation, and post-generation/pre-emission ACL revalidation.
- **`backend/app/security/auth.py`:**
  - Added JWKS refresh-on-miss for key rotation and optional `expected_scopes`/`expected_roles` checks in `EntraIDAuthProvider`.
- **`.env.example` & `.github/workflows/ci-eval.yml`:**
  - Separated `MIGRATION_DATABASE_URL`, `APP_DATABASE_URL`, `DATABASE_URL`, and `TEST_DATABASE_URL`.
  - Updated CI real-model gate to require `docs/phase5_1_approved_baseline.json` (fails closed with exit code 2 if missing; never silently compares legacy Phase 5 baseline).

## 4. Verification Results
- **Phase 6.1 test suite (`backend/tests/test_phase6_1_security.py`):** **5/5 PASSED** including:
  - `test_m2_strict_app_database_url_refuses_fallback`
  - `test_m8_entra_jwks_key_rotation_and_scope_enforcement`
  - `test_m1_m2_m4_m7_m9_rls_restricted_login_version_acls_and_admin_boundaries` (independent restricted `LOGIN` role, direct protected-table queries on `documents`/`document_pages`/`chunks`/`document_acls`/`security_audit_events`, `users.password_hash` blocked, `SET LOCAL ROLE rag_user` blocked, v1 allowed / v2 hidden, cross-tenant ACL principal blocked, reader/manager admin guards, auditor-only audit reads)
  - `test_m3_m5_m6_secure_langgraph_spies_revocation_and_checkpoints` (genuine LangGraph node trace, reranker & LLM context spies, prompt-injection immunity, thread hijack blocked, group revocation sanitizes checkpoint, disabled user rejected)
  - `test_m12_live_e2e_secure_langgraph_ollama_demo` (live PostgreSQL + restricted login + local embeddings + genuine LangGraph + local Ollama: authorized HR answered, general employee abstained, Tenant B abstained, revoked HR abstained)
- **Legacy migration test (`test_live_legacy_milestone_6_migration_and_provenance`):** **PASSED** (verifies full incremental upgrade path including `009` and `010`).

## 5. Remaining Limitations
- Live Azure Microsoft Entra ID and Azure Key Vault were **NOT EXECUTED** (no Azure subscription; mocked/optional only).
- Table-owner role (`rag_user`) bypasses RLS as the trusted maintenance/migration role; ordinary application runtime must connect via `APP_DATABASE_URL` verified by `verify_restricted_runtime_connection()`.
- Conversation checkpoints remain process-local (`InMemorySaver`) until Phase 7.
- Application-set PostgreSQL GUCs do not defend against arbitrary SQL execution by a compromised runtime process.

## 6. Phase 7 Readiness
**READY** to proceed to Phase 7 (**Production FastAPI Backend, React Frontend, and End-to-End Enterprise Knowledge Application**) once the user approves committing and pushing Phase 6.1.

