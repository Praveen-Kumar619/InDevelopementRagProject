# Phase 7 API Reference (`/api/v1`)

All protected routes require `Authorization: Bearer <jwt>` and optionally `X-Tenant-Id: <workspace>` (validated against active database membership).

## Health
- `GET /health/live` — Liveness probe (`{"status": "ok"}`).
- `GET /health/ready` — Readiness probe verifying PostgreSQL, restricted runtime role (`NOBYPASSRLS`, non-owner), and local Ollama availability.

## Authentication & Workspaces
- `POST /api/v1/auth/login` — Email/password login returning HS256 access JWT, active tenant, roles, permissions, and authorized workspaces.
- `POST /api/v1/auth/logout` — Client-side credential clearing notice (stateless JWTs remain valid until expiry).
- `GET /api/v1/auth/me` — Verified current user identity, roles, permissions, groups, and workspaces.
- `GET /api/v1/tenants` — Active workspaces for the authenticated user.

## Secure Agentic Chat & Persistent Conversations
- `POST /api/v1/chat/query` — Executes genuine Phase 4.1 LangGraph `StateGraph` via `SecureAgenticRAGService`, persists user message, authorized answer, citations, and evidence provenance. Returns safe operational trace (no raw chain-of-thought or internal state).
- `GET /api/v1/conversations` — Lists authenticated user's conversations in active tenant.
- `POST /api/v1/conversations` — Creates a new persistent conversation.
- `GET /api/v1/conversations/{conversation_id}` — Restores conversation; suppresses previously saved assistant answers whose influencing document versions are no longer authorized.
- `DELETE /api/v1/conversations/{conversation_id}` — Deletes owned conversation.

## Documents, Source Viewer & Ingestion Jobs
- `POST /api/v1/documents/upload` — Accepts `.pdf`, `.docx`, `.txt` (size-limited, sanitized filename, isolated temp dir), creates durable `ingestion_jobs` record, runs ingestion asynchronously under tenant RLS.
- `GET /api/v1/ingestion/jobs/{job_id}` — Checks ingestion job status (`queued`, `processing`, `completed`, `failed`, `cancelled`, `interrupted`).
- `GET /api/v1/documents` — Lists authorized `(document_id, document_version)` records with search & pagination.
- `GET /api/v1/documents/{document_id}/versions/{version}/pages/{page_number}` — Returns authorized extracted page text (enforces exact version ACL on every call).
- `DELETE /api/v1/documents/{document_id}` — Deletes document (requires `document:delete`).

## Administration & Security Audit
- `GET /api/v1/roles` — Lists RBAC roles and permissions (requires `tenant:membership:manage`).
- `GET /api/v1/users` — Lists tenant users, roles, groups (requires `tenant:membership:manage`).
- `POST /api/v1/users/{user_id}/roles` — Assigns tenant role with self-escalation & rank checks.
- `GET /api/v1/groups`, `POST /api/v1/groups`, `POST /api/v1/groups/{group_id}/members` — Tenant group management.
- `GET/POST/DELETE /api/v1/documents/{document_id}/acl` — Version-specific ACL inspection, grant, and revocation (requires `document:acl:manage`, blocks `document_manager` self-grant on restricted docs).
- `GET /api/v1/audit/events` — Tenant-scoped audit logs (requires `audit:read`).

## Evaluations
- `GET /api/v1/evaluations/summary` — Genuine historical Phase 5 retrieval + Phase 5.1 smoke metadata & regression gate status.
- `GET /api/v1/evaluations/runs` — Available saved evaluation artifacts.
- `GET /api/v1/evaluations/regression-status` — Explicit modern baseline approval status (fail-closed when missing).

