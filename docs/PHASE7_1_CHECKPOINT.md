# Phase 7.1 Checkpoint — Application Integration, Security Hardening & End-to-End Validation

**Status:** COMPLETE (local-first verified on isolated schemas; live browser click-through & live Azure Entra/Key Vault remain `NOT EXECUTED`; migrations `011` and `012` tested on isolated schemas and pending explicit approval before applying to `public`)
**Branch:** `phase-2-advanced-ingestion`
**Date:** 2027-01-01

## 1. Original Phase 7 Issues & Root Causes Fixed
1. **Persistent conversation memory not restored into LangGraph:** `POST /api/v1/chat/query` instantiated a new `SecureAgenticRAGService` per request without passing prior authorized history. Fixed by adding `history_override` to `AgenticRAGService.ask()` and `SecureAgenticRAGService.ask()`, loading bounded prior messages from PostgreSQL, and excluding any assistant message whose supporting `(document_id, document_version)` was revoked.
2. **Child-record RLS gaps in Migration 011:** `message_citations`, `message_evidence_resources`, and `ingestion_jobs` had tenant-only `FOR ALL` policies. Fixed in new versioned migration **`012_phase_7_1_application_security_hardening`** with explicit `SELECT`/`INSERT`/`UPDATE`/`DELETE` policies bound to parent message/conversation ownership (or explicit admin/ingest permission for jobs).
3. **Privileged `AUTH_DATABASE_URL` & missing `rag_admin` role:** Added narrowly scoped `rag_auth` (`SELECT` on `users(user_id, email, password_hash, is_active)` + audit `INSERT`; **NO** document/chunk access) and `rag_admin` (RBAC/groups/memberships/ACLs ONLY; **NO** raw chunk access) NOLOGIN roles, `provision_auth_login()`, `provision_admin_login()`, `verify_restricted_auth_connection()`, and admin endpoints (`DELETE /users/{id}/roles/{role}`, `DELETE /groups/{id}/members/{uid}`).
4. **Initial document ownership upload gap:** `document_manager` could not self-grant initial read ACL on a newly uploaded document. Fixed via narrowly scoped `SECURITY DEFINER` PostgreSQL function `grant_initial_document_owner_acl()` which strictly verifies `app.tenant_id`, `app.user_id`, `document:ingest`, `document:read`, and **ZERO existing ACL rows** before granting initial owner read. Upload worker also revalidates `refresh_security_context()` before ingestion starts.
5. **Evaluation dashboard schema mismatch:** Phase 5 JSON uses `tier1_retrieval_all_eval` (`evidence_recall_at_5`, `doc_mrr_at_5`, `mean_retrieval_ms`) rather than `recall_at_5`/`mrr_at_5`/`mean_latency_ms`. Added normalization layer in `backend/app/api/routers/evaluations.py` exposing exact Phase 5 retrieval values, all 4 Phase 5.1 smoke RAGAS metrics with denominators, and honest `"Blocked — approved modern evaluation baseline required."` gate status.
6. **Execution profile clarity:** Added `RAG_EXECUTION_PROFILE` (`fast_local` vs `fully_verified`) in `AppSettings`, exposed on `/health/ready` and `ChatQueryResponse`.
7. **Frontend polish:** Replaced one-shot 2.5s job check with bounded continuous polling until terminal state (cleaned up on unmount/workspace switch) in `DocumentsPage.tsx`, added `AbortController` and `"Completed Processing Steps"` wording in `ChatPage.tsx`, and rendered normalized Phase 5 retrieval + Phase 5.1 4-metric RAGAS tables in `EvaluationsPage`.

## 2. Verification Results
- **Frontend `npm run typecheck` & `npm run build`:** **PASS** (`dist/assets/index-DyLo8Vh-.js`, 298.23 kB, gzip 92.63 kB, 4.84s).
- **Phase 7.1 security & integration suite (`backend/tests/test_phase7_1_security.py`):** **2/2 PASSED** (104.71s), covering exact evaluation normalization, 3 independent restricted LOGIN roles (`rag_runtime`/`rag_auth`/`rag_admin`), `rag_auth` document denial, admin role/group assign+revoke, actual HTTP TXT upload reaching `completed` with initial owner ACL, `grant_initial_document_owner_acl()` refusing already-ACL'd docs, child-record RLS blocking same-tenant users, and multi-turn conversation restoration with revocation suppression.

## 3. Remaining Limitations & Database Safety
- Migrations `011` and `012` are tested on isolated schemas; run `--dry-run` / backup / `--apply` on dev `public` schema with explicit approval before starting the live local app.
- Live interactive browser click-through was **NOT EXECUTED** in this headless CLI session.
- Live Azure Microsoft Entra ID and Azure Key Vault remain **NOT EXECUTED**.

## 4. Phase 8 Readiness
**READY** for Phase 8 (**Deployment, Containerization, Observability, CI/CD, and 5,000+ Document Scalability Validation**) after user approval.

