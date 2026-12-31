# Authentication Setup Guide (Phase 6)

## Mode A — Local Development Authentication (Zero Cost)
1. Set environment variables in your local `.env` (never commit `.env`):
   - `RAG_LOCAL_DEV_AUTH_ENABLED=1`
   - `RAG_JWT_SIGNING_SECRET=<32+ character random secret>`
   - `RAG_JWT_ISSUER=rag-platform-local`
   - `RAG_JWT_AUDIENCE=rag-platform-api`
2. Passwords are hashed with **bcrypt** (`hash_password()` / `verify_password()`). No hardcoded admin accounts exist.
3. `LocalJWTAuthProvider` refuses to instantiate unless `enabled=True` is explicitly provided.

## Mode B — Microsoft Entra ID (RS256, Optional)
Configure when integrating with Azure Entra ID (Phase 8+):
- `ENTRA_CLIENT_ID`: Application (client) ID of the API registration.
- `ENTRA_TENANT_IDS`: Comma-separated allowlist of trusted directory `tid` values.
- `ENTRA_API_AUDIENCE`: Expected API access-token audience (`api://<client-id>`).
- External identities map via stable `(provider, oid/sub)` in `external_identities` to local `users` and tenant-scoped `tenant_memberships`.
- **Status:** Locally validated using real RSA-2048 keypairs and mocked JWKS discovery; **live Azure Entra verification NOT YET EXECUTED** (no Azure subscription required for local dev).

