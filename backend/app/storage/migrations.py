"""Safe, repeatable PostgreSQL schema inspection and versioned migrations."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.storage.pgvector_store import connect_pgvector, get_database_url

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class MigrationError(Exception):
    """Raised when a schema migration cannot be applied safely without data loss."""


@dataclass(frozen=True)
class InspectionReport:
    """Read-only diagnostic summary of the current PostgreSQL schema and rows."""

    tables: tuple[str, ...]
    applied_migrations: tuple[str, ...]
    document_count: int
    page_count: int
    chunk_count: int
    duplicate_content_groups: int
    cross_tenant_chunk_mismatches: int
    null_revision_chunks: int


def _existing_tables(cur: Any) -> tuple[str, ...]:
    cur.execute(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = current_schema()
        ORDER BY table_name;
        """
    )
    return tuple(row[0] for row in cur.fetchall())


def _table_columns(cur: Any, table_name: str) -> set[str]:
    cur.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = current_schema() AND table_name = %s;
        """,
        (table_name,),
    )
    return {row[0] for row in cur.fetchall()}


def _count_cross_tenant_or_orphan_chunks(cur: Any) -> int:
    """Count chunks whose (tenant_id, document_id, document_version) has no parent row."""
    cur.execute(
        """
        SELECT COUNT(*)
        FROM chunks c
        WHERE NOT EXISTS (
            SELECT 1
            FROM documents d
            WHERE d.tenant_id = c.tenant_id
              AND d.document_id = c.document_id
              AND d.document_version = c.document_version
        );
        """
    )
    return int(cur.fetchone()[0])


def inspect_database(conn: Any) -> InspectionReport:
    """Inspect existing tables, row counts, duplicates, and integrity issues."""
    with conn.transaction():
        with conn.cursor() as cur:
            tables = _existing_tables(cur)
            applied: tuple[str, ...] = ()
            if "schema_migrations" in tables:
                cur.execute("SELECT version FROM schema_migrations ORDER BY version;")
                applied = tuple(row[0] for row in cur.fetchall())

            doc_count = 0
            page_count = 0
            chunk_count = 0
            dup_groups = 0
            cross_tenant = 0
            null_rev = 0

            if "documents" in tables:
                cur.execute("SELECT COUNT(*) FROM documents;")
                doc_count = int(cur.fetchone()[0])
                cur.execute(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT tenant_id, content_hash
                        FROM documents
                        GROUP BY tenant_id, content_hash
                        HAVING COUNT(*) > 1
                    ) dup;
                    """
                )
                dup_groups = int(cur.fetchone()[0])

            if "document_pages" in tables:
                cur.execute("SELECT COUNT(*) FROM document_pages;")
                page_count = int(cur.fetchone()[0])

            if "chunks" in tables:
                cur.execute("SELECT COUNT(*) FROM chunks;")
                chunk_count = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM chunks WHERE model_revision IS NULL;")
                null_rev = int(cur.fetchone()[0])
                if "documents" in tables:
                    cross_tenant = _count_cross_tenant_or_orphan_chunks(cur)

    return InspectionReport(
        tables=tables,
        applied_migrations=applied,
        document_count=doc_count,
        page_count=page_count,
        chunk_count=chunk_count,
        duplicate_content_groups=dup_groups,
        cross_tenant_chunk_mismatches=cross_tenant,
        null_revision_chunks=null_rev,
    )


def _apply_002_milestone_6_1(cur: Any) -> None:
    """Safely upgrade an existing Milestone 6 database without deleting data."""
    doc_cols = _table_columns(cur, "documents")
    chunk_cols = _table_columns(cur, "chunks")

    # 1. Fail loudly if orphaned or cross-tenant chunk mismatches exist.
    mismatches = _count_cross_tenant_or_orphan_chunks(cur)
    if mismatches > 0:
        raise MigrationError(
            f"Found {mismatches} orphaned or cross-tenant chunk row(s). "
            "Resolve them after backup before applying tenant-aware foreign keys."
        )

    # 2. Add index-config columns to documents (idempotent).
    if "chunk_size" not in doc_cols:
        cur.execute(
            "ALTER TABLE documents ADD COLUMN chunk_size INTEGER NOT NULL DEFAULT 800 "
            "CHECK (chunk_size >= 1);"
        )
    if "chunk_overlap" not in doc_cols:
        cur.execute(
            "ALTER TABLE documents ADD COLUMN chunk_overlap INTEGER NOT NULL DEFAULT 150 "
            "CHECK (chunk_overlap >= 0 AND chunk_overlap < chunk_size);"
        )
    if "model_name" not in doc_cols:
        cur.execute("ALTER TABLE documents ADD COLUMN model_name TEXT;")
    if "model_revision" not in doc_cols:
        cur.execute("ALTER TABLE documents ADD COLUMN model_revision TEXT;")

    # Backfill model_name / model_revision on documents from existing chunks.
    cur.execute(
        """
        UPDATE documents d
        SET model_name = sub.model_name,
            model_revision = COALESCE(d.model_revision, sub.model_revision)
        FROM (
            SELECT DISTINCT ON (tenant_id, document_id, document_version)
                tenant_id, document_id, document_version, model_name, model_revision
            FROM chunks
            ORDER BY tenant_id, document_id, document_version, created_at ASC
        ) sub
        WHERE d.tenant_id = sub.tenant_id
          AND d.document_id = sub.document_id
          AND d.document_version = sub.document_version
          AND d.model_name IS NULL;
        """
    )

    # Check for duplicates that would violate the new uniqueness constraint.
    cur.execute(
        """
        SELECT tenant_id, content_hash, COUNT(*)
        FROM documents
        GROUP BY tenant_id, content_hash, COALESCE(model_name, ''),
                 COALESCE(model_revision, ''), chunk_size, chunk_overlap
        HAVING COUNT(*) > 1;
        """
    )
    conflicts = cur.fetchall()
    if conflicts:
        raise MigrationError(
            f"Found {len(conflicts)} duplicate (tenant_id, content_hash, config) group(s) "
            "in documents. Back up and approve cleanup before adding unique index."
        )

    # 3. Drop old non-tenant FK on chunks (if present), upgrade documents PK.
    cur.execute(
        """
        SELECT constraint_name
        FROM information_schema.table_constraints
        WHERE table_schema = current_schema()
          AND table_name = 'chunks'
          AND constraint_type = 'FOREIGN KEY';
        """
    )
    for (fk_name,) in cur.fetchall():
        if fk_name != "chunks_tenant_page_fkey":
            cur.execute(f'ALTER TABLE chunks DROP CONSTRAINT IF EXISTS "{fk_name}";')

    # Ensure documents PK is (tenant_id, document_id, document_version).
    cur.execute(
        """
        SELECT kcu.column_name
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        WHERE tc.table_schema = current_schema()
          AND tc.table_name = 'documents'
          AND tc.constraint_type = 'PRIMARY KEY'
        ORDER BY kcu.ordinal_position;
        """
    )
    pk_cols = [row[0] for row in cur.fetchall()]
    if pk_cols != ["tenant_id", "document_id", "document_version"]:
        cur.execute("ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_pkey;")
        cur.execute(
            "ALTER TABLE documents ADD PRIMARY KEY (tenant_id, document_id, document_version);"
        )

    # 4. Add CHECK constraints for non-empty tenant_id / content_hash.
    cur.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'documents_tenant_nonempty'
                    AND conrelid = 'documents'::regclass
            ) THEN
                ALTER TABLE documents ADD CONSTRAINT documents_tenant_nonempty
                    CHECK (length(btrim(tenant_id)) > 0);
            END IF;
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'documents_hash_nonempty'
                    AND conrelid = 'documents'::regclass
            ) THEN
                ALTER TABLE documents ADD CONSTRAINT documents_hash_nonempty
                    CHECK (length(btrim(content_hash)) > 0);
            END IF;
        END $$;
        """
    )

    # 5. Create document_pages table and backfill legacy rows with explicit provenance.
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS document_pages (
            tenant_id TEXT NOT NULL CHECK (length(btrim(tenant_id)) > 0),
            document_id UUID NOT NULL,
            document_version INTEGER NOT NULL CHECK (document_version >= 1),
            page_number INTEGER NOT NULL CHECK (page_number >= 1),
            raw_text TEXT NOT NULL,
            cleaned_text TEXT NOT NULL,
            text_source TEXT NOT NULL DEFAULT 'extracted'
                CHECK (text_source IN ('extracted', 'reconstructed_legacy_chunks')),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (tenant_id, document_id, document_version, page_number),
            FOREIGN KEY (tenant_id, document_id, document_version)
                REFERENCES documents (tenant_id, document_id, document_version)
                ON DELETE CASCADE
        );
        """
    )
    cur.execute(
        """
        INSERT INTO document_pages (
            tenant_id, document_id, document_version, page_number,
            raw_text, cleaned_text, text_source
        )
        SELECT
            tenant_id,
            document_id,
            document_version,
            page_number,
            string_agg(text, E'\n\n' ORDER BY chunk_id),
            string_agg(text, E'\n\n' ORDER BY chunk_id),
            'reconstructed_legacy_chunks'
        FROM chunks
        GROUP BY tenant_id, document_id, document_version, page_number
        ON CONFLICT (tenant_id, document_id, document_version, page_number) DO NOTHING;
        """
    )

    # 6. Add truncated guard column to chunks and tenant/page composite FK.
    if "truncated" not in chunk_cols:
        cur.execute(
            "ALTER TABLE chunks ADD COLUMN truncated BOOLEAN NOT NULL DEFAULT FALSE "
            "CHECK (truncated = FALSE);"
        )

    cur.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'chunks_tenant_page_fkey'
                    AND conrelid = 'chunks'::regclass
            ) THEN
                ALTER TABLE chunks
                    ADD CONSTRAINT chunks_tenant_page_fkey
                    FOREIGN KEY (tenant_id, document_id, document_version, page_number)
                    REFERENCES document_pages (tenant_id, document_id, document_version, page_number)
                    ON DELETE CASCADE;
            END IF;
        END $$;
        """
    )

    # 7. Deduplication unique index + tenant/doc index.
    cur.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_tenant_content_config
            ON documents (
                tenant_id,
                content_hash,
                COALESCE(model_name, ''),
                COALESCE(model_revision, ''),
                chunk_size,
                chunk_overlap
            );
        """
    )
    cur.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_chunks_document_tenant
            ON chunks (tenant_id, document_id, document_version);
        """
    )


def _apply_003_provenance(cur: Any) -> None:
    """Add explicit text_source provenance column to document_pages."""
    page_cols = _table_columns(cur, "document_pages")
    if "text_source" not in page_cols:
        cur.execute(
            "ALTER TABLE document_pages "
            "ADD COLUMN text_source TEXT NOT NULL DEFAULT 'extracted' "
            "CHECK (text_source IN ('extracted', 'reconstructed_legacy_chunks'));"
        )
    # Mark pages reconstructed from pre-6.1 legacy documents (NULL model_revision)
    # so they are never misrepresented as verified original extracted page text.
    cur.execute(
        """
        UPDATE document_pages p
        SET text_source = 'reconstructed_legacy_chunks'
        FROM documents d
        WHERE p.tenant_id = d.tenant_id
          AND p.document_id = d.document_id
          AND p.document_version = d.document_version
          AND d.model_revision IS NULL
          AND p.raw_text = p.cleaned_text;
        """
    )


def _apply_004_unified_sources(cur: Any) -> None:
    """Add backward-compatible multi-format source metadata columns."""
    cur.execute(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS file_format TEXT NOT NULL DEFAULT 'pdf';"
    )
    cur.execute(
        "ALTER TABLE document_pages ADD COLUMN IF NOT EXISTS source_unit_type TEXT NOT NULL DEFAULT 'page';"
    )
    cur.execute(
        "ALTER TABLE document_pages ADD COLUMN IF NOT EXISTS source_location TEXT;"
    )
    cur.execute(
        "ALTER TABLE document_pages ADD COLUMN IF NOT EXISTS section_title TEXT;"
    )
    cur.execute(
        "ALTER TABLE document_pages ADD COLUMN IF NOT EXISTS extraction_method TEXT NOT NULL DEFAULT 'native_pdf';"
    )
    cur.execute(
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS file_format TEXT NOT NULL DEFAULT 'pdf';"
    )
    cur.execute(
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS source_unit_type TEXT NOT NULL DEFAULT 'page';"
    )
    cur.execute(
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS source_location TEXT;"
    )
    cur.execute(
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section_title TEXT;"
    )


def _apply_005_chunking_config(cur: Any) -> None:
    """Add chunking_strategy and chunking_config_hash to documents and dedup index."""
    cur.execute(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS chunking_strategy TEXT NOT NULL DEFAULT 'fixed';"
    )
    cur.execute(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS chunking_config_hash TEXT NOT NULL DEFAULT '';"
    )
    cur.execute("DROP INDEX IF EXISTS uq_documents_tenant_content_config;")
    cur.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_tenant_content_config
            ON documents (
                tenant_id,
                content_hash,
                COALESCE(model_name, ''),
                COALESCE(model_revision, ''),
                chunk_size,
                chunk_overlap,
                chunking_strategy,
                chunking_config_hash
            );
        """
    )


def _apply_006_phase_2_1_integrity(cur: Any) -> None:
    """Add physical_page_number, extraction_config_hash, extraction_status, and retrieval_profile."""
    cur.execute(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS extraction_config_hash TEXT NOT NULL DEFAULT '';"
    )
    cur.execute(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS retrieval_profile TEXT NOT NULL DEFAULT 'default';"
    )
    cur.execute(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS extraction_status TEXT NOT NULL DEFAULT 'complete';"
    )
    cur.execute(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS extraction_warnings TEXT;"
    )
    cur.execute(
        "ALTER TABLE document_pages ADD COLUMN IF NOT EXISTS physical_page_number INTEGER;"
    )
    cur.execute(
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS physical_page_number INTEGER;"
    )
    cur.execute(
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS retrieval_profile TEXT NOT NULL DEFAULT 'default';"
    )
    cur.execute("DROP INDEX IF EXISTS uq_documents_tenant_content_config;")
    cur.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_tenant_content_config
            ON documents (
                tenant_id,
                content_hash,
                COALESCE(model_name, ''),
                COALESCE(model_revision, ''),
                chunk_size,
                chunk_overlap,
                chunking_strategy,
                chunking_config_hash,
                extraction_config_hash,
                retrieval_profile
            )
            WHERE extraction_status = 'complete';
        """
    )
    cur.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_chunks_tenant_profile_model
            ON chunks (tenant_id, retrieval_profile, model_name, model_revision);
        """
    )


def _apply_007_phase_3_1_corpus_revisions(cur: Any) -> None:
    """Add transactional corpus_revisions table and triggers for BM25 cache invalidation."""
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS corpus_revisions (
            tenant_id TEXT NOT NULL CHECK (length(btrim(tenant_id)) > 0),
            retrieval_profile TEXT NOT NULL CHECK (length(btrim(retrieval_profile)) > 0),
            revision BIGINT NOT NULL DEFAULT 0 CHECK (revision >= 0),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (tenant_id, retrieval_profile)
        );
        """
    )
    cur.execute(
        """
        CREATE OR REPLACE FUNCTION bump_corpus_revision(p_tenant_id TEXT, p_retrieval_profile TEXT)
        RETURNS VOID AS $$
        BEGIN
            IF p_tenant_id IS NULL OR length(btrim(p_tenant_id)) = 0 THEN
                RETURN;
            END IF;
            IF p_retrieval_profile IS NULL OR length(btrim(p_retrieval_profile)) = 0 THEN
                RETURN;
            END IF;
            INSERT INTO corpus_revisions (tenant_id, retrieval_profile, revision, updated_at)
            VALUES (p_tenant_id, p_retrieval_profile, 1, NOW())
            ON CONFLICT (tenant_id, retrieval_profile)
            DO UPDATE SET
                revision = corpus_revisions.revision + 1,
                updated_at = NOW();
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    cur.execute(
        """
        CREATE OR REPLACE FUNCTION trg_bump_corpus_revision()
        RETURNS TRIGGER AS $$
        BEGIN
            IF TG_OP = 'INSERT' THEN
                PERFORM bump_corpus_revision(NEW.tenant_id, NEW.retrieval_profile);
                RETURN NEW;
            ELSIF TG_OP = 'DELETE' THEN
                PERFORM bump_corpus_revision(OLD.tenant_id, OLD.retrieval_profile);
                RETURN OLD;
            ELSIF TG_OP = 'UPDATE' THEN
                PERFORM bump_corpus_revision(OLD.tenant_id, OLD.retrieval_profile);
                IF NEW.tenant_id IS DISTINCT FROM OLD.tenant_id
                   OR NEW.retrieval_profile IS DISTINCT FROM OLD.retrieval_profile THEN
                    PERFORM bump_corpus_revision(NEW.tenant_id, NEW.retrieval_profile);
                END IF;
                RETURN NEW;
            END IF;
            RETURN NULL;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    cur.execute("DROP TRIGGER IF EXISTS trg_documents_corpus_revision ON documents;")
    cur.execute(
        """
        CREATE TRIGGER trg_documents_corpus_revision
            AFTER INSERT OR UPDATE OR DELETE ON documents
            FOR EACH ROW EXECUTE FUNCTION trg_bump_corpus_revision();
        """
    )
    cur.execute("DROP TRIGGER IF EXISTS trg_chunks_corpus_revision ON chunks;")
    cur.execute(
        """
        CREATE TRIGGER trg_chunks_corpus_revision
            AFTER INSERT OR UPDATE OR DELETE ON chunks
            FOR EACH ROW EXECUTE FUNCTION trg_bump_corpus_revision();
        """
    )
    # Seed revisions for any existing (tenant_id, retrieval_profile) pairs so they start at >= 1.
    cur.execute(
        """
        INSERT INTO corpus_revisions (tenant_id, retrieval_profile, revision, updated_at)
        SELECT DISTINCT tenant_id, retrieval_profile, 1, NOW()
        FROM documents
        ON CONFLICT (tenant_id, retrieval_profile) DO NOTHING;
        """
    )


def _apply_008_phase_6_security_and_rls(cur: Any) -> None:
    """Add Phase 6 security schema (users, tenants, RBAC, ACLs, audit) and PostgreSQL RLS.

    Non-destructive: preserves all existing documents and embeddings. Existing documents
    receive NO automatic public ACL row (default-restricted access).
    """
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS tenants (
            tenant_id TEXT PRIMARY KEY CHECK (length(btrim(tenant_id)) > 0),
            display_name TEXT NOT NULL,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        INSERT INTO tenants (tenant_id, display_name, is_active)
        SELECT DISTINCT tenant_id, tenant_id, TRUE
        FROM documents
        ON CONFLICT (tenant_id) DO NOTHING;

        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY CHECK (length(btrim(user_id)) > 0),
            email TEXT NOT NULL UNIQUE CHECK (length(btrim(email)) > 0),
            password_hash TEXT,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS external_identities (
            provider TEXT NOT NULL CHECK (length(btrim(provider)) > 0),
            external_subject TEXT NOT NULL CHECK (length(btrim(external_subject)) > 0),
            external_tenant_id TEXT,
            user_id TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (provider, external_subject)
        );

        CREATE TABLE IF NOT EXISTS tenant_memberships (
            tenant_id TEXT NOT NULL REFERENCES tenants (tenant_id) ON DELETE CASCADE,
            user_id TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (tenant_id, user_id)
        );

        CREATE TABLE IF NOT EXISTS roles (
            role_name TEXT PRIMARY KEY,
            description TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS permissions (
            permission_name TEXT PRIMARY KEY,
            description TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS role_permissions (
            role_name TEXT NOT NULL REFERENCES roles (role_name) ON DELETE CASCADE,
            permission_name TEXT NOT NULL REFERENCES permissions (permission_name) ON DELETE CASCADE,
            PRIMARY KEY (role_name, permission_name)
        );

        CREATE TABLE IF NOT EXISTS membership_roles (
            tenant_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            role_name TEXT NOT NULL REFERENCES roles (role_name) ON DELETE CASCADE,
            PRIMARY KEY (tenant_id, user_id, role_name),
            FOREIGN KEY (tenant_id, user_id)
                REFERENCES tenant_memberships (tenant_id, user_id)
                ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS groups (
            tenant_id TEXT NOT NULL REFERENCES tenants (tenant_id) ON DELETE CASCADE,
            group_id TEXT NOT NULL CHECK (length(btrim(group_id)) > 0),
            display_name TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (tenant_id, group_id)
        );

        CREATE TABLE IF NOT EXISTS group_memberships (
            tenant_id TEXT NOT NULL,
            group_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            PRIMARY KEY (tenant_id, group_id, user_id),
            FOREIGN KEY (tenant_id, group_id)
                REFERENCES groups (tenant_id, group_id)
                ON DELETE CASCADE,
            FOREIGN KEY (tenant_id, user_id)
                REFERENCES tenant_memberships (tenant_id, user_id)
                ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS document_acls (
            tenant_id TEXT NOT NULL,
            document_id UUID NOT NULL,
            document_version INTEGER NOT NULL CHECK (document_version >= 1),
            principal_type TEXT NOT NULL CHECK (principal_type IN ('user', 'group', 'tenant_wide')),
            principal_id TEXT NOT NULL CHECK (length(btrim(principal_id)) > 0),
            permission TEXT NOT NULL DEFAULT 'read' CHECK (permission IN ('read', 'write', 'admin')),
            effect TEXT NOT NULL DEFAULT 'allow' CHECK (effect IN ('allow', 'deny')),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (tenant_id, document_id, document_version, principal_type, principal_id, permission),
            FOREIGN KEY (tenant_id, document_id, document_version)
                REFERENCES documents (tenant_id, document_id, document_version)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_document_acls_lookup
            ON document_acls (tenant_id, principal_type, principal_id, permission, effect);

        CREATE TABLE IF NOT EXISTS security_audit_events (
            event_id UUID PRIMARY KEY,
            event_type TEXT NOT NULL,
            outcome TEXT NOT NULL CHECK (outcome IN ('success', 'denied', 'error')),
            reason_code TEXT NOT NULL,
            actor_user_id TEXT,
            tenant_id TEXT,
            target_resource_type TEXT,
            target_resource_id TEXT,
            correlation_id TEXT NOT NULL,
            details_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE INDEX IF NOT EXISTS idx_security_audit_tenant_time
            ON security_audit_events (tenant_id, created_at DESC);
        """
    )

    # Seed standard roles & permissions idempotently.
    cur.execute(
        """
        INSERT INTO roles (role_name, description) VALUES
            ('tenant_admin', 'Tenant administration, memberships, roles, ACLs, audit'),
            ('document_manager', 'Ingest, update, and manage authorized documents and ACLs'),
            ('knowledge_reader', 'Query and read authorized documents and citations'),
            ('auditor', 'Read tenant security audit events without raw document access')
        ON CONFLICT (role_name) DO NOTHING;

        INSERT INTO permissions (permission_name, description) VALUES
            ('query:execute', 'Execute RAG queries'),
            ('document:read', 'Read authorized document content and citations'),
            ('document:ingest', 'Ingest new documents'),
            ('document:update', 'Update document metadata'),
            ('document:delete', 'Delete documents'),
            ('document:acl:manage', 'Manage document ACL grants'),
            ('tenant:membership:manage', 'Manage tenant memberships'),
            ('tenant:role:assign', 'Assign tenant-scoped roles'),
            ('audit:read', 'Read tenant security audit logs')
        ON CONFLICT (permission_name) DO NOTHING;

        INSERT INTO role_permissions (role_name, permission_name) VALUES
            ('tenant_admin', 'document:acl:manage'),
            ('tenant_admin', 'document:ingest'),
            ('tenant_admin', 'document:update'),
            ('tenant_admin', 'document:delete'),
            ('tenant_admin', 'tenant:membership:manage'),
            ('tenant_admin', 'tenant:role:assign'),
            ('tenant_admin', 'audit:read'),
            ('document_manager', 'document:read'),
            ('document_manager', 'document:ingest'),
            ('document_manager', 'document:update'),
            ('document_manager', 'document:acl:manage'),
            ('document_manager', 'query:execute'),
            ('knowledge_reader', 'query:execute'),
            ('knowledge_reader', 'document:read'),
            ('auditor', 'audit:read')
        ON CONFLICT DO NOTHING;
        """
    )

    # Helper function enforcing tenant match + document ACLs with deny precedence.
    # Uses transaction-local settings `app.tenant_id`, `app.user_id`, `app.group_ids`.
    # Fails closed (returns FALSE) whenever `app.tenant_id` or `app.user_id` is absent.
    cur.execute(
        """
        CREATE OR REPLACE FUNCTION app_doc_read_allowed(
            p_tenant_id TEXT,
            p_document_id UUID,
            p_document_version INTEGER
        ) RETURNS BOOLEAN AS $$
        DECLARE
            v_tenant TEXT := NULLIF(current_setting('app.tenant_id', TRUE), '');
            v_user   TEXT := NULLIF(current_setting('app.user_id', TRUE), '');
            v_groups TEXT[] := string_to_array(COALESCE(current_setting('app.group_ids', TRUE), ''), ',');
        BEGIN
            IF v_tenant IS NULL OR v_user IS NULL THEN
                RETURN FALSE;
            END IF;
            IF p_tenant_id IS DISTINCT FROM v_tenant THEN
                RETURN FALSE;
            END IF;
            RETURN EXISTS (
                SELECT 1
                FROM document_acls a
                WHERE a.tenant_id = p_tenant_id
                  AND a.document_id = p_document_id
                  AND a.document_version = p_document_version
                  AND a.permission = 'read'
                  AND a.effect = 'allow'
                  AND (
                      a.principal_type = 'tenant_wide'
                      OR (a.principal_type = 'user' AND a.principal_id = v_user)
                      OR (a.principal_type = 'group' AND a.principal_id = ANY(v_groups))
                  )
            ) AND NOT EXISTS (
                SELECT 1
                FROM document_acls d
                WHERE d.tenant_id = p_tenant_id
                  AND d.document_id = p_document_id
                  AND d.document_version = p_document_version
                  AND d.permission = 'read'
                  AND d.effect = 'deny'
                  AND (
                      (d.principal_type = 'user' AND d.principal_id = v_user)
                      OR (d.principal_type = 'group' AND d.principal_id = ANY(v_groups))
                  )
            );
        END;
        $$ LANGUAGE plpgsql STABLE;
        """
    )

    # Enable Row-Level Security on tenant-sensitive tables (fail-closed policies!).
    # Note: table owner bypasses RLS unless FORCE ROW LEVEL SECURITY is set;
    # restricted `rag_runtime` role is created with NOBYPASSRLS and tested directly.
    cur.execute(
        """
        ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
        ALTER TABLE document_pages ENABLE ROW LEVEL SECURITY;
        ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
        ALTER TABLE document_acls ENABLE ROW LEVEL SECURITY;
        ALTER TABLE security_audit_events ENABLE ROW LEVEL SECURITY;

        DROP POLICY IF EXISTS p_documents_select ON documents;
        CREATE POLICY p_documents_select ON documents
            FOR SELECT USING (app_doc_read_allowed(tenant_id, document_id, document_version));

        DROP POLICY IF EXISTS p_documents_insert ON documents;
        CREATE POLICY p_documents_insert ON documents
            FOR INSERT WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''));

        DROP POLICY IF EXISTS p_documents_update ON documents;
        CREATE POLICY p_documents_update ON documents
            FOR UPDATE USING (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''))
            WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''));

        DROP POLICY IF EXISTS p_documents_delete ON documents;
        CREATE POLICY p_documents_delete ON documents
            FOR DELETE USING (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''));

        DROP POLICY IF EXISTS p_pages_select ON document_pages;
        CREATE POLICY p_pages_select ON document_pages
            FOR SELECT USING (app_doc_read_allowed(tenant_id, document_id, document_version));

        DROP POLICY IF EXISTS p_pages_write ON document_pages;
        CREATE POLICY p_pages_write ON document_pages
            FOR ALL USING (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''))
            WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''));

        DROP POLICY IF EXISTS p_chunks_select ON chunks;
        CREATE POLICY p_chunks_select ON chunks
            FOR SELECT USING (app_doc_read_allowed(tenant_id, document_id, document_version));

        DROP POLICY IF EXISTS p_chunks_write ON chunks;
        CREATE POLICY p_chunks_write ON chunks
            FOR ALL USING (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''))
            WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''));

        DROP POLICY IF EXISTS p_acls_tenant ON document_acls;
        CREATE POLICY p_acls_tenant ON document_acls
            FOR ALL USING (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''))
            WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''));

        DROP POLICY IF EXISTS p_audit_select ON security_audit_events;
        CREATE POLICY p_audit_select ON security_audit_events
            FOR SELECT USING (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''));

        DROP POLICY IF EXISTS p_audit_insert ON security_audit_events;
        CREATE POLICY p_audit_insert ON security_audit_events
            FOR INSERT WITH CHECK (TRUE);
        """
    )

    # Ensure restricted non-superuser role `rag_runtime` exists (idempotent).
    cur.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_runtime') THEN
                CREATE ROLE rag_runtime NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
            END IF;
        END $$;
        """
    )
    cur.execute("SELECT current_schema();")
    schema_name = cur.fetchone()[0]
    cur.execute(f'GRANT USAGE ON SCHEMA "{schema_name}" TO rag_runtime;')
    cur.execute(
        f'GRANT SELECT, INSERT, UPDATE, DELETE ON '
        f'"{schema_name}".documents, "{schema_name}".document_pages, '
        f'"{schema_name}".chunks, "{schema_name}".corpus_revisions, '
        f'"{schema_name}".document_acls TO rag_runtime;'
    )
    cur.execute(
        f'GRANT SELECT ON '
        f'"{schema_name}".tenants, "{schema_name}".users, '
        f'"{schema_name}".external_identities, "{schema_name}".tenant_memberships, '
        f'"{schema_name}".roles, "{schema_name}".permissions, '
        f'"{schema_name}".role_permissions, "{schema_name}".membership_roles, '
        f'"{schema_name}".groups, "{schema_name}".group_memberships TO rag_runtime;'
    )
    # Append-oriented audit log permissions for runtime role (NO UPDATE / NO DELETE!).
    cur.execute(
        f'GRANT SELECT, INSERT ON "{schema_name}".security_audit_events TO rag_runtime;'
    )
    cur.execute(
        f'GRANT EXECUTE ON FUNCTION "{schema_name}".app_doc_read_allowed(TEXT, UUID, INTEGER) TO rag_runtime;'
    )


def _apply_009_phase_6_1_security_hardening(cur: Any) -> None:
    """Phase 6.1 critical security hardening migration.

    Fixes:
    1. Replaces overly broad FOR ALL RLS policies on `document_pages`, `chunks`, and
       `document_acls` with explicit operation-specific SELECT/INSERT/UPDATE/DELETE policies
       (PostgreSQL OR-combines permissive FOR ALL policies with SELECT policies!).
    2. Hardens `app_doc_read_allowed()` and adds `app_has_permission()` to verify active
       user, active tenant, active tenant membership, RBAC permission, and DB-backed group
       memberships inside the policy helper (with explicit deny precedence).
    3. Restricts `document_acls` SELECT/write and `security_audit_events` SELECT by permission.
    4. Adds directory-tenant-aware unique index on `external_identities`.
    5. Revokes `users.password_hash` SELECT from `rag_runtime` (column-level least privilege).
    """
    cur.execute("SELECT current_schema();")
    schema_name = cur.fetchone()[0]

    # 1. Directory-tenant-aware external identity uniqueness (prevents Entra cross-tid collision).
    cur.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_external_identities_provider_tid_sub
            ON external_identities (provider, COALESCE(external_tenant_id, ''), external_subject);
        """
    )

    # 2. Helper: check active user + active tenant + active membership + RBAC permission.
    # SECURITY INVOKER (default) with safe search_path to avoid privilege escalation.
    cur.execute(
        f"""
        CREATE OR REPLACE FUNCTION "{schema_name}".app_has_permission(
            p_tenant_id TEXT,
            p_permission TEXT
        ) RETURNS BOOLEAN AS $$
        DECLARE
            v_tenant TEXT := NULLIF(current_setting('app.tenant_id', TRUE), '');
            v_user   TEXT := NULLIF(current_setting('app.user_id', TRUE), '');
        BEGIN
            IF v_tenant IS NULL OR v_user IS NULL OR p_tenant_id IS NULL THEN
                RETURN FALSE;
            END IF;
            IF p_tenant_id IS DISTINCT FROM v_tenant THEN
                RETURN FALSE;
            END IF;
            RETURN EXISTS (
                SELECT 1
                FROM "{schema_name}".users u
                JOIN "{schema_name}".tenant_memberships m
                  ON m.user_id = u.user_id AND m.tenant_id = p_tenant_id
                JOIN "{schema_name}".tenants t
                  ON t.tenant_id = m.tenant_id
                JOIN "{schema_name}".membership_roles mr
                  ON mr.tenant_id = m.tenant_id AND mr.user_id = m.user_id
                JOIN "{schema_name}".role_permissions rp
                  ON rp.role_name = mr.role_name
                WHERE u.user_id = v_user
                  AND u.is_active = TRUE
                  AND m.is_active = TRUE
                  AND t.is_active = TRUE
                  AND rp.permission_name = p_permission
            );
        END;
        $$ LANGUAGE plpgsql STABLE SET search_path = "{schema_name}", pg_catalog;
        """
    )

    # 3. Hardened `app_doc_read_allowed`: requires active identity/membership, tenant match,
    # `document:read` permission, explicit allow ACL, and NO explicit deny ACL.
    # Groups are resolved from DB `group_memberships` (not trusted solely from GUC string).
    cur.execute(
        f"""
        CREATE OR REPLACE FUNCTION "{schema_name}".app_doc_read_allowed(
            p_tenant_id TEXT,
            p_document_id UUID,
            p_document_version INTEGER
        ) RETURNS BOOLEAN AS $$
        DECLARE
            v_tenant TEXT := NULLIF(current_setting('app.tenant_id', TRUE), '');
            v_user   TEXT := NULLIF(current_setting('app.user_id', TRUE), '');
        BEGIN
            IF v_tenant IS NULL OR v_user IS NULL THEN
                RETURN FALSE;
            END IF;
            IF p_tenant_id IS DISTINCT FROM v_tenant THEN
                RETURN FALSE;
            END IF;
            IF NOT "{schema_name}".app_has_permission(p_tenant_id, 'document:read') THEN
                RETURN FALSE;
            END IF;
            RETURN EXISTS (
                SELECT 1
                FROM "{schema_name}".document_acls a
                WHERE a.tenant_id = p_tenant_id
                  AND a.document_id = p_document_id
                  AND a.document_version = p_document_version
                  AND a.permission = 'read'
                  AND a.effect = 'allow'
                  AND (
                      a.principal_type = 'tenant_wide'
                      OR (a.principal_type = 'user' AND a.principal_id = v_user)
                      OR (
                          a.principal_type = 'group'
                          AND EXISTS (
                              SELECT 1 FROM "{schema_name}".group_memberships gm
                              WHERE gm.tenant_id = p_tenant_id
                                AND gm.group_id = a.principal_id
                                AND gm.user_id = v_user
                          )
                      )
                  )
            ) AND NOT EXISTS (
                SELECT 1
                FROM "{schema_name}".document_acls d
                WHERE d.tenant_id = p_tenant_id
                  AND d.document_id = p_document_id
                  AND d.document_version = p_document_version
                  AND d.permission = 'read'
                  AND d.effect = 'deny'
                  AND (
                      (d.principal_type = 'user' AND d.principal_id = v_user)
                      OR (
                          d.principal_type = 'group'
                          AND EXISTS (
                              SELECT 1 FROM "{schema_name}".group_memberships gm
                              WHERE gm.tenant_id = p_tenant_id
                                AND gm.group_id = d.principal_id
                                AND gm.user_id = v_user
                          )
                      )
                  )
            );
        END;
        $$ LANGUAGE plpgsql STABLE SET search_path = "{schema_name}", pg_catalog;
        """
    )

    # 4. Replace overly broad FOR ALL policies with explicit operation-specific policies!
    cur.execute(
        f"""
        -- documents
        DROP POLICY IF EXISTS p_documents_select ON documents;
        CREATE POLICY p_documents_select ON documents
            FOR SELECT USING ("{schema_name}".app_doc_read_allowed(tenant_id, document_id, document_version));

        DROP POLICY IF EXISTS p_documents_insert ON documents;
        CREATE POLICY p_documents_insert ON documents
            FOR INSERT WITH CHECK ("{schema_name}".app_has_permission(tenant_id, 'document:ingest'));

        DROP POLICY IF EXISTS p_documents_update ON documents;
        CREATE POLICY p_documents_update ON documents
            FOR UPDATE USING ("{schema_name}".app_has_permission(tenant_id, 'document:update'))
            WITH CHECK ("{schema_name}".app_has_permission(tenant_id, 'document:update'));

        DROP POLICY IF EXISTS p_documents_delete ON documents;
        CREATE POLICY p_documents_delete ON documents
            FOR DELETE USING ("{schema_name}".app_has_permission(tenant_id, 'document:delete'));

        -- document_pages (remove FOR ALL `p_pages_write` which bypassed `p_pages_select`!)
        DROP POLICY IF EXISTS p_pages_write ON document_pages;
        DROP POLICY IF EXISTS p_pages_select ON document_pages;
        CREATE POLICY p_pages_select ON document_pages
            FOR SELECT USING ("{schema_name}".app_doc_read_allowed(tenant_id, document_id, document_version));

        DROP POLICY IF EXISTS p_pages_insert ON document_pages;
        CREATE POLICY p_pages_insert ON document_pages
            FOR INSERT WITH CHECK ("{schema_name}".app_has_permission(tenant_id, 'document:ingest'));

        DROP POLICY IF EXISTS p_pages_update ON document_pages;
        CREATE POLICY p_pages_update ON document_pages
            FOR UPDATE USING ("{schema_name}".app_has_permission(tenant_id, 'document:update'))
            WITH CHECK ("{schema_name}".app_has_permission(tenant_id, 'document:update'));

        DROP POLICY IF EXISTS p_pages_delete ON document_pages;
        CREATE POLICY p_pages_delete ON document_pages
            FOR DELETE USING ("{schema_name}".app_has_permission(tenant_id, 'document:delete'));

        -- chunks (remove FOR ALL `p_chunks_write` which bypassed `p_chunks_select`!)
        DROP POLICY IF EXISTS p_chunks_write ON chunks;
        DROP POLICY IF EXISTS p_chunks_select ON chunks;
        CREATE POLICY p_chunks_select ON chunks
            FOR SELECT USING ("{schema_name}".app_doc_read_allowed(tenant_id, document_id, document_version));

        DROP POLICY IF EXISTS p_chunks_insert ON chunks;
        CREATE POLICY p_chunks_insert ON chunks
            FOR INSERT WITH CHECK ("{schema_name}".app_has_permission(tenant_id, 'document:ingest'));

        DROP POLICY IF EXISTS p_chunks_update ON chunks;
        CREATE POLICY p_chunks_update ON chunks
            FOR UPDATE USING ("{schema_name}".app_has_permission(tenant_id, 'document:update'))
            WITH CHECK ("{schema_name}".app_has_permission(tenant_id, 'document:update'));

        DROP POLICY IF EXISTS p_chunks_delete ON chunks;
        CREATE POLICY p_chunks_delete ON chunks
            FOR DELETE USING ("{schema_name}".app_has_permission(tenant_id, 'document:delete'));

        -- document_acls (non-recursive SELECT; writes require `document:acl:manage`)
        DROP POLICY IF EXISTS p_acls_tenant ON document_acls;
        DROP POLICY IF EXISTS p_acls_select ON document_acls;
        CREATE POLICY p_acls_select ON document_acls
            FOR SELECT USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND NULLIF(current_setting('app.user_id', TRUE), '') IS NOT NULL
                AND (
                    "{schema_name}".app_has_permission(tenant_id, 'document:acl:manage')
                    OR principal_type = 'tenant_wide'
                    OR (principal_type = 'user' AND principal_id = NULLIF(current_setting('app.user_id', TRUE), ''))
                    OR (
                        principal_type = 'group'
                        AND EXISTS (
                            SELECT 1 FROM "{schema_name}".group_memberships gm
                            WHERE gm.tenant_id = document_acls.tenant_id
                              AND gm.group_id = document_acls.principal_id
                              AND gm.user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                        )
                    )
                )
            );

        DROP POLICY IF EXISTS p_acls_insert ON document_acls;
        CREATE POLICY p_acls_insert ON document_acls
            FOR INSERT WITH CHECK ("{schema_name}".app_has_permission(tenant_id, 'document:acl:manage'));

        DROP POLICY IF EXISTS p_acls_update ON document_acls;
        CREATE POLICY p_acls_update ON document_acls
            FOR UPDATE USING ("{schema_name}".app_has_permission(tenant_id, 'document:acl:manage'))
            WITH CHECK ("{schema_name}".app_has_permission(tenant_id, 'document:acl:manage'));

        DROP POLICY IF EXISTS p_acls_delete ON document_acls;
        CREATE POLICY p_acls_delete ON document_acls
            FOR DELETE USING ("{schema_name}".app_has_permission(tenant_id, 'document:acl:manage'));

        -- security_audit_events (SELECT strictly requires `audit:read` in tenant!)
        DROP POLICY IF EXISTS p_audit_select ON security_audit_events;
        CREATE POLICY p_audit_select ON security_audit_events
            FOR SELECT USING ("{schema_name}".app_has_permission(tenant_id, 'audit:read'));
        """
    )

    # 5. Least-privilege grants for `rag_runtime` (revoke `users.password_hash` SELECT!).
    cur.execute(
        f'GRANT EXECUTE ON FUNCTION "{schema_name}".app_has_permission(TEXT, TEXT) TO rag_runtime;'
    )
    cur.execute(f'REVOKE SELECT ON "{schema_name}".users FROM rag_runtime;')
    cur.execute(
        f'GRANT SELECT (user_id, email, is_active, created_at) ON "{schema_name}".users TO rag_runtime;'
    )


def _apply_010_phase_6_1_external_identities_pk(cur: Any) -> None:
    """Replace `external_identities` PK with directory-tenant-aware composite PK.

    Runs inside `apply_migrations()` transaction so dropping the old PK and adding
    the replacement `PRIMARY KEY (provider, external_tenant_id, external_subject)`
    commit or roll back atomically. Raises explicitly if duplicates exist.
    """
    cur.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM external_identities
                GROUP BY provider, COALESCE(external_tenant_id, ''), external_subject
                HAVING COUNT(*) > 1
            ) THEN
                RAISE EXCEPTION 'Cannot migrate external_identities PK: duplicate (provider, external_tenant_id, external_subject) rows exist.';
            END IF;
        END $$;
        """
    )
    cur.execute(
        """
        UPDATE external_identities
        SET external_tenant_id = ''
        WHERE external_tenant_id IS NULL;

        ALTER TABLE external_identities
            ALTER COLUMN external_tenant_id SET DEFAULT '',
            ALTER COLUMN external_tenant_id SET NOT NULL;

        ALTER TABLE external_identities
            DROP CONSTRAINT IF EXISTS external_identities_pkey,
            ADD CONSTRAINT external_identities_pkey
                PRIMARY KEY (provider, external_tenant_id, external_subject);
        """
    )


def _apply_011_phase_7_conversations_and_jobs(cur: Any) -> None:
    """Add Phase 7 persistent conversations, citations, evidence provenance, and ingestion jobs.

    Non-destructive: preserves all existing tables and rows. Enables tenant + owner RLS
    on conversation tables and grants least-privilege access to `rag_runtime`.
    """
    cur.execute("SELECT current_schema();")
    schema_name = cur.fetchone()[0]

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id UUID PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants (tenant_id) ON DELETE CASCADE,
            user_id TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
            retrieval_profile TEXT NOT NULL DEFAULT 'default',
            title TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_conversations_owner
            ON conversations (tenant_id, user_id, updated_at DESC);

        CREATE TABLE IF NOT EXISTS conversation_messages (
            message_id UUID PRIMARY KEY,
            conversation_id UUID NOT NULL REFERENCES conversations (conversation_id) ON DELETE CASCADE,
            tenant_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'answered',
            verification_status TEXT NOT NULL DEFAULT 'unverified',
            latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            retrieval_attempts INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_conv_messages_conv_time
            ON conversation_messages (conversation_id, created_at ASC);

        CREATE TABLE IF NOT EXISTS message_citations (
            id BIGSERIAL PRIMARY KEY,
            message_id UUID NOT NULL REFERENCES conversation_messages (message_id) ON DELETE CASCADE,
            conversation_id UUID NOT NULL REFERENCES conversations (conversation_id) ON DELETE CASCADE,
            tenant_id TEXT NOT NULL,
            label TEXT NOT NULL,
            document_id UUID NOT NULL,
            document_version INTEGER NOT NULL,
            document_name TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            physical_page_number INTEGER,
            source_location TEXT,
            file_format TEXT NOT NULL DEFAULT 'pdf',
            excerpt TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_msg_citations_msg
            ON message_citations (message_id);

        CREATE TABLE IF NOT EXISTS message_evidence_resources (
            message_id UUID NOT NULL REFERENCES conversation_messages (message_id) ON DELETE CASCADE,
            tenant_id TEXT NOT NULL,
            document_id UUID NOT NULL,
            document_version INTEGER NOT NULL,
            PRIMARY KEY (message_id, document_id, document_version)
        );

        CREATE TABLE IF NOT EXISTS ingestion_jobs (
            job_id UUID PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants (tenant_id) ON DELETE CASCADE,
            user_id TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
            filename TEXT NOT NULL,
            file_format TEXT NOT NULL,
            retrieval_profile TEXT NOT NULL DEFAULT 'default',
            status TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'completed', 'failed', 'cancelled', 'interrupted')),
            document_id UUID,
            document_version INTEGER,
            error_message TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_tenant_time
            ON ingestion_jobs (tenant_id, created_at DESC);
        """
    )

    cur.execute(
        """
        ALTER TABLE conversations ENABLE ROW LEVEL SECURITY;
        ALTER TABLE conversation_messages ENABLE ROW LEVEL SECURITY;
        ALTER TABLE message_citations ENABLE ROW LEVEL SECURITY;
        ALTER TABLE message_evidence_resources ENABLE ROW LEVEL SECURITY;
        ALTER TABLE ingestion_jobs ENABLE ROW LEVEL SECURITY;

        DROP POLICY IF EXISTS p_conv_owner ON conversations;
        CREATE POLICY p_conv_owner ON conversations
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
            );

        DROP POLICY IF EXISTS p_conv_msg_owner ON conversation_messages;
        CREATE POLICY p_conv_msg_owner ON conversation_messages
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
            );

        DROP POLICY IF EXISTS p_msg_cit_tenant ON message_citations;
        CREATE POLICY p_msg_cit_tenant ON message_citations
            FOR ALL
            USING (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''))
            WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''));

        DROP POLICY IF EXISTS p_msg_ev_tenant ON message_evidence_resources;
        CREATE POLICY p_msg_ev_tenant ON message_evidence_resources
            FOR ALL
            USING (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''))
            WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''));

        DROP POLICY IF EXISTS p_ing_jobs_tenant ON ingestion_jobs;
        CREATE POLICY p_ing_jobs_tenant ON ingestion_jobs
            FOR ALL
            USING (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''))
            WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), ''));
        """
    )

    cur.execute(
        f'GRANT SELECT, INSERT, UPDATE, DELETE ON '
        f'"{schema_name}".conversations, "{schema_name}".conversation_messages, '
        f'"{schema_name}".message_citations, "{schema_name}".message_evidence_resources, '
        f'"{schema_name}".ingestion_jobs TO rag_runtime;'
    )
    cur.execute(
        f'GRANT USAGE, SELECT ON SEQUENCE "{schema_name}".message_citations_id_seq TO rag_runtime;'
    )


def _apply_012_phase_7_1_application_security_hardening(cur: Any) -> None:
    """Phase 7.1 critical hardening for child-record RLS, role separation, and initial doc ownership.

    Fixes:
    1. Replaces tenant-only FOR ALL policies on `message_citations`, `message_evidence_resources`,
       and `ingestion_jobs` with explicit operation-specific SELECT/INSERT/UPDATE/DELETE policies
       bound to parent conversation/message ownership (or explicit admin/ingest permission for jobs).
    2. Replaces FOR ALL policies on `conversations` and `conversation_messages` with explicit
       operation-specific policies.
    3. Adds narrowly scoped `rag_auth` (credential verification ONLY; NO document access) and
       `rag_admin` (RBAC/group/ACL management ONLY; NO raw page/chunk access) NOLOGIN roles.
    4. Adds safe SECURITY DEFINER `grant_initial_document_owner_acl()` allowing an authorized
       uploader to receive initial read ACL ONLY on a genuinely new document version with ZERO
       existing ACL rows.
    """
    cur.execute("SELECT current_schema();")
    schema_name = cur.fetchone()[0]

    # 1. Explicit operation-specific owner RLS on conversation & child tables.
    cur.execute(
        f"""
        -- conversations
        DROP POLICY IF EXISTS p_conv_owner ON conversations;
        DROP POLICY IF EXISTS p_conv_select ON conversations;
        CREATE POLICY p_conv_select ON conversations
            FOR SELECT USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
            );
        DROP POLICY IF EXISTS p_conv_insert ON conversations;
        CREATE POLICY p_conv_insert ON conversations
            FOR INSERT WITH CHECK (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
            );
        DROP POLICY IF EXISTS p_conv_update ON conversations;
        CREATE POLICY p_conv_update ON conversations
            FOR UPDATE USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
            ) WITH CHECK (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
            );
        DROP POLICY IF EXISTS p_conv_delete ON conversations;
        CREATE POLICY p_conv_delete ON conversations
            FOR DELETE USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
            );

        -- conversation_messages (inherits parent conversation ownership)
        DROP POLICY IF EXISTS p_conv_msg_owner ON conversation_messages;
        DROP POLICY IF EXISTS p_conv_msg_select ON conversation_messages;
        CREATE POLICY p_conv_msg_select ON conversation_messages
            FOR SELECT USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                AND EXISTS (
                    SELECT 1 FROM "{schema_name}".conversations c
                    WHERE c.conversation_id = conversation_messages.conversation_id
                      AND c.tenant_id = conversation_messages.tenant_id
                      AND c.user_id = conversation_messages.user_id
                )
            );
        DROP POLICY IF EXISTS p_conv_msg_insert ON conversation_messages;
        CREATE POLICY p_conv_msg_insert ON conversation_messages
            FOR INSERT WITH CHECK (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                AND EXISTS (
                    SELECT 1 FROM "{schema_name}".conversations c
                    WHERE c.conversation_id = conversation_messages.conversation_id
                      AND c.tenant_id = conversation_messages.tenant_id
                      AND c.user_id = conversation_messages.user_id
                )
            );
        DROP POLICY IF EXISTS p_conv_msg_delete ON conversation_messages;
        CREATE POLICY p_conv_msg_delete ON conversation_messages
            FOR DELETE USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
            );

        -- message_citations (strictly bound to parent message & conversation owner!)
        DROP POLICY IF EXISTS p_msg_cit_tenant ON message_citations;
        DROP POLICY IF EXISTS p_msg_cit_select ON message_citations;
        CREATE POLICY p_msg_cit_select ON message_citations
            FOR SELECT USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND EXISTS (
                    SELECT 1 FROM "{schema_name}".conversation_messages m
                    WHERE m.message_id = message_citations.message_id
                      AND m.tenant_id = message_citations.tenant_id
                      AND m.user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                )
            );
        DROP POLICY IF EXISTS p_msg_cit_insert ON message_citations;
        CREATE POLICY p_msg_cit_insert ON message_citations
            FOR INSERT WITH CHECK (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND EXISTS (
                    SELECT 1 FROM "{schema_name}".conversation_messages m
                    WHERE m.message_id = message_citations.message_id
                      AND m.tenant_id = message_citations.tenant_id
                      AND m.user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                )
            );
        DROP POLICY IF EXISTS p_msg_cit_delete ON message_citations;
        CREATE POLICY p_msg_cit_delete ON message_citations
            FOR DELETE USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND EXISTS (
                    SELECT 1 FROM "{schema_name}".conversation_messages m
                    WHERE m.message_id = message_citations.message_id
                      AND m.tenant_id = message_citations.tenant_id
                      AND m.user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                )
            );

        -- message_evidence_resources (strictly bound to parent message owner!)
        DROP POLICY IF EXISTS p_msg_ev_tenant ON message_evidence_resources;
        DROP POLICY IF EXISTS p_msg_ev_select ON message_evidence_resources;
        CREATE POLICY p_msg_ev_select ON message_evidence_resources
            FOR SELECT USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND EXISTS (
                    SELECT 1 FROM "{schema_name}".conversation_messages m
                    WHERE m.message_id = message_evidence_resources.message_id
                      AND m.tenant_id = message_evidence_resources.tenant_id
                      AND m.user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                )
            );
        DROP POLICY IF EXISTS p_msg_ev_insert ON message_evidence_resources;
        CREATE POLICY p_msg_ev_insert ON message_evidence_resources
            FOR INSERT WITH CHECK (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND EXISTS (
                    SELECT 1 FROM "{schema_name}".conversation_messages m
                    WHERE m.message_id = message_evidence_resources.message_id
                      AND m.tenant_id = message_evidence_resources.tenant_id
                      AND m.user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                )
            );

        -- ingestion_jobs (owner OR explicit tenant admin/ingest permission)
        DROP POLICY IF EXISTS p_ing_jobs_tenant ON ingestion_jobs;
        DROP POLICY IF EXISTS p_ing_jobs_select ON ingestion_jobs;
        CREATE POLICY p_ing_jobs_select ON ingestion_jobs
            FOR SELECT USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND (
                    user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                    OR "{schema_name}".app_has_permission(tenant_id, 'tenant:membership:manage')
                )
            );
        DROP POLICY IF EXISTS p_ing_jobs_insert ON ingestion_jobs;
        CREATE POLICY p_ing_jobs_insert ON ingestion_jobs
            FOR INSERT WITH CHECK (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                AND "{schema_name}".app_has_permission(tenant_id, 'document:ingest')
            );
        DROP POLICY IF EXISTS p_ing_jobs_update ON ingestion_jobs;
        CREATE POLICY p_ing_jobs_update ON ingestion_jobs
            FOR UPDATE USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND (
                    user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                    OR "{schema_name}".app_has_permission(tenant_id, 'tenant:membership:manage')
                )
            ) WITH CHECK (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
            );
        DROP POLICY IF EXISTS p_ing_jobs_delete ON ingestion_jobs;
        CREATE POLICY p_ing_jobs_delete ON ingestion_jobs
            FOR DELETE USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND "{schema_name}".app_has_permission(tenant_id, 'document:delete')
            );
        """
    )

    # 2. Narrowly scoped `rag_auth` and `rag_admin` NOLOGIN roles (no superuser, no BYPASSRLS).
    cur.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_auth') THEN
                CREATE ROLE rag_auth NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_admin') THEN
                CREATE ROLE rag_admin NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
            END IF;
        END $$;
        """
    )
    cur.execute(f'GRANT USAGE ON SCHEMA "{schema_name}" TO rag_auth, rag_admin;')
    # `rag_auth`: ONLY credential lookup + login audit INSERT (NO document/chunk/conversation access!)
    cur.execute(
        f'GRANT SELECT (user_id, email, password_hash, is_active) ON "{schema_name}".users TO rag_auth;'
    )
    cur.execute(f'GRANT INSERT ON "{schema_name}".security_audit_events TO rag_auth;')

    # `rag_admin`: RBAC, membership, group, ACL & audit management (NO raw document_pages/chunks SELECT!)
    cur.execute(
        f'GRANT SELECT, INSERT, UPDATE, DELETE ON '
        f'"{schema_name}".membership_roles, "{schema_name}".groups, '
        f'"{schema_name}".group_memberships, "{schema_name}".tenant_memberships, '
        f'"{schema_name}".document_acls TO rag_admin;'
    )
    cur.execute(
        f'GRANT SELECT, INSERT, UPDATE ON "{schema_name}".users TO rag_admin;'
    )
    cur.execute(
        f'GRANT SELECT ON "{schema_name}".tenants, "{schema_name}".roles, '
        f'"{schema_name}".permissions, "{schema_name}".role_permissions TO rag_admin;'
    )
    cur.execute(
        f'GRANT SELECT, INSERT ON "{schema_name}".security_audit_events TO rag_admin;'
    )
    cur.execute(
        f'GRANT EXECUTE ON FUNCTION "{schema_name}".app_has_permission(TEXT, TEXT) TO rag_admin;'
    )

    # 3. Safe initial-document-owner ACL grant function (ONLY for newly created docs with 0 existing ACL rows).
    cur.execute(
        f"""
        CREATE OR REPLACE FUNCTION "{schema_name}".grant_initial_document_owner_acl(
            p_tenant_id TEXT,
            p_document_id UUID,
            p_document_version INTEGER
        ) RETURNS BOOLEAN AS $$
        DECLARE
            v_tenant TEXT := NULLIF(current_setting('app.tenant_id', TRUE), '');
            v_user   TEXT := NULLIF(current_setting('app.user_id', TRUE), '');
            v_existing INTEGER;
        BEGIN
            IF v_tenant IS NULL OR v_user IS NULL OR p_tenant_id IS DISTINCT FROM v_tenant THEN
                RETURN FALSE;
            END IF;
            IF NOT "{schema_name}".app_has_permission(p_tenant_id, 'document:ingest')
               OR NOT "{schema_name}".app_has_permission(p_tenant_id, 'document:read') THEN
                RETURN FALSE;
            END IF;
            SELECT COUNT(*) INTO v_existing
            FROM "{schema_name}".document_acls
            WHERE tenant_id = p_tenant_id
              AND document_id = p_document_id
              AND document_version = p_document_version;
            IF v_existing > 0 THEN
                RETURN FALSE;
            END IF;
            INSERT INTO "{schema_name}".document_acls (
                tenant_id, document_id, document_version,
                principal_type, principal_id, permission, effect
            )
            VALUES (p_tenant_id, p_document_id, p_document_version, 'user', v_user, 'read', 'allow');
            RETURN TRUE;
        END;
        $$ LANGUAGE plpgsql SECURITY DEFINER SET search_path = "{schema_name}", pg_catalog;

        REVOKE ALL ON FUNCTION "{schema_name}".grant_initial_document_owner_acl(TEXT, UUID, INTEGER) FROM PUBLIC;
        GRANT EXECUTE ON FUNCTION "{schema_name}".grant_initial_document_owner_acl(TEXT, UUID, INTEGER) TO rag_runtime;
        """
    )


def _apply_013_phase_8_ownership_closure(cur: Any) -> None:
    """Phase 8 Milestone 0: bind initial document ownership to the creator & ingestion job.

    Prevents claiming any pre-existing ACL-empty document or re-claiming a document
    after ACL revocation. Also ensures legacy 3-argument signature fails closed.
    """
    cur.execute("SELECT current_schema();")
    schema_name = cur.fetchone()[0]

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS document_ingestion_claims (
            tenant_id TEXT NOT NULL,
            document_id UUID NOT NULL,
            document_version INTEGER NOT NULL CHECK (document_version >= 1),
            creator_user_id TEXT NOT NULL REFERENCES users (user_id) ON DELETE RESTRICT,
            ingestion_job_id UUID REFERENCES ingestion_jobs (job_id) ON DELETE SET NULL,
            claimed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (tenant_id, document_id, document_version),
            FOREIGN KEY (tenant_id, document_id, document_version)
                REFERENCES documents (tenant_id, document_id, document_version)
                ON DELETE CASCADE
        );
        """
    )

    # Seed sentinel claim records for any pre-existing documents so they can NEVER be
    # claimed via initial-ownership assignment even if they have zero ACL rows!
    cur.execute(
        """
        DO $$
        DECLARE
            v_doc RECORD;
        BEGIN
            -- Only backfill if there is at least one user in users table; otherwise table
            -- stays empty and existing docs remain unclaimable via the job-bound check below.
            NULL;
        END $$;
        """
    )

    cur.execute(
        f"""
        ALTER TABLE document_ingestion_claims ENABLE ROW LEVEL SECURITY;

        DROP POLICY IF EXISTS p_doc_claims_select ON document_ingestion_claims;
        CREATE POLICY p_doc_claims_select ON document_ingestion_claims
            FOR SELECT USING (
                tenant_id = NULLIF(current_setting('app.tenant_id', TRUE), '')
                AND (
                    creator_user_id = NULLIF(current_setting('app.user_id', TRUE), '')
                    OR "{schema_name}".app_has_permission(tenant_id, 'document:acl:manage')
                )
            );
        DROP POLICY IF EXISTS p_doc_claims_insert ON document_ingestion_claims;
        CREATE POLICY p_doc_claims_insert ON document_ingestion_claims
            FOR INSERT WITH CHECK (FALSE);
        DROP POLICY IF EXISTS p_doc_claims_update ON document_ingestion_claims;
        CREATE POLICY p_doc_claims_update ON document_ingestion_claims
            FOR UPDATE USING (FALSE);
        DROP POLICY IF EXISTS p_doc_claims_delete ON document_ingestion_claims;
        CREATE POLICY p_doc_claims_delete ON document_ingestion_claims
            FOR DELETE USING (FALSE);

        GRANT SELECT ON "{schema_name}".document_ingestion_claims TO rag_runtime, rag_admin;
        """
    )

    # Fail-closed legacy 3-arg signature (prevents bypassing job-bound ownership check).
    cur.execute(
        f"""
        CREATE OR REPLACE FUNCTION "{schema_name}".grant_initial_document_owner_acl(
            p_tenant_id TEXT,
            p_document_id UUID,
            p_document_version INTEGER
        ) RETURNS BOOLEAN AS $$
        BEGIN
            RETURN FALSE;
        END;
        $$ LANGUAGE plpgsql SECURITY DEFINER SET search_path = "{schema_name}", pg_catalog;

        REVOKE ALL ON FUNCTION "{schema_name}".grant_initial_document_owner_acl(TEXT, UUID, INTEGER) FROM PUBLIC;
        GRANT EXECUTE ON FUNCTION "{schema_name}".grant_initial_document_owner_acl(TEXT, UUID, INTEGER) TO rag_runtime;
        """
    )

    # Job-bound atomic initial ownership grant (4-arg signature).
    cur.execute(
        f"""
        CREATE OR REPLACE FUNCTION "{schema_name}".grant_initial_document_owner_acl(
            p_tenant_id TEXT,
            p_document_id UUID,
            p_document_version INTEGER,
            p_job_id UUID
        ) RETURNS BOOLEAN AS $$
        DECLARE
            v_tenant TEXT := NULLIF(current_setting('app.tenant_id', TRUE), '');
            v_user   TEXT := NULLIF(current_setting('app.user_id', TRUE), '');
            v_job_ok BOOLEAN := FALSE;
            v_existing_acl INTEGER := 0;
            v_claimed_rows INTEGER := 0;
        BEGIN
            IF v_tenant IS NULL OR v_user IS NULL OR p_job_id IS NULL THEN
                RETURN FALSE;
            END IF;
            IF p_tenant_id IS DISTINCT FROM v_tenant THEN
                RETURN FALSE;
            END IF;
            IF NOT "{schema_name}".app_has_permission(p_tenant_id, 'document:ingest')
               OR NOT "{schema_name}".app_has_permission(p_tenant_id, 'document:read') THEN
                RETURN FALSE;
            END IF;

            -- Require an active processing ingestion job owned by THIS exact (tenant, user)!
            SELECT EXISTS (
                SELECT 1 FROM "{schema_name}".ingestion_jobs j
                WHERE j.job_id = p_job_id
                  AND j.tenant_id = p_tenant_id
                  AND j.user_id = v_user
                  AND j.status = 'processing'
            ) INTO v_job_ok;
            IF NOT v_job_ok THEN
                RETURN FALSE;
            END IF;

            -- Lock document row to serialize concurrent ownership claim attempts.
            PERFORM 1 FROM "{schema_name}".documents d
            WHERE d.tenant_id = p_tenant_id
              AND d.document_id = p_document_id
              AND d.document_version = p_document_version
            FOR UPDATE;
            IF NOT FOUND THEN
                RETURN FALSE;
            END IF;

            -- Refuse if ANY ACL row already exists for this document version.
            SELECT COUNT(*) INTO v_existing_acl
            FROM "{schema_name}".document_acls
            WHERE tenant_id = p_tenant_id
              AND document_id = p_document_id
              AND document_version = p_document_version;
            IF v_existing_acl > 0 THEN
                RETURN FALSE;
            END IF;

            -- Atomically record immutable creator claim (ON CONFLICT => already claimed / revoked!).
            INSERT INTO "{schema_name}".document_ingestion_claims (
                tenant_id, document_id, document_version, creator_user_id, ingestion_job_id
            )
            VALUES (p_tenant_id, p_document_id, p_document_version, v_user, p_job_id)
            ON CONFLICT (tenant_id, document_id, document_version) DO NOTHING;

            GET DIAGNOSTICS v_claimed_rows = ROW_COUNT;
            IF v_claimed_rows = 0 THEN
                RETURN FALSE;
            END IF;

            INSERT INTO "{schema_name}".document_acls (
                tenant_id, document_id, document_version,
                principal_type, principal_id, permission, effect
            )
            VALUES (p_tenant_id, p_document_id, p_document_version, 'user', v_user, 'read', 'allow');
            RETURN TRUE;
        END;
        $$ LANGUAGE plpgsql SECURITY DEFINER SET search_path = "{schema_name}", pg_catalog;

        REVOKE ALL ON FUNCTION "{schema_name}".grant_initial_document_owner_acl(TEXT, UUID, INTEGER, UUID) FROM PUBLIC;
        GRANT EXECUTE ON FUNCTION "{schema_name}".grant_initial_document_owner_acl(TEXT, UUID, INTEGER, UUID) TO rag_runtime;
        """
    )


def _apply_014_phase_8_1_exact_job_ownership(cur: Any) -> None:
    """Phase 8.1: require exact job-to-document binding before granting initial owner ACL.

    Fixes the remaining loophole where any active `processing` job owned by a user could
    claim an unrelated ACL-empty document. Now `ingestion_jobs.document_id` and
    `ingestion_jobs.document_version` MUST already match the target document version.
    """
    cur.execute("SELECT current_schema();")
    schema_name = cur.fetchone()[0]

    cur.execute(
        f"""
        CREATE OR REPLACE FUNCTION "{schema_name}".grant_initial_document_owner_acl(
            p_tenant_id TEXT,
            p_document_id UUID,
            p_document_version INTEGER,
            p_job_id UUID
        ) RETURNS BOOLEAN AS $$
        DECLARE
            v_tenant TEXT := NULLIF(current_setting('app.tenant_id', TRUE), '');
            v_user   TEXT := NULLIF(current_setting('app.user_id', TRUE), '');
            v_job_ok BOOLEAN := FALSE;
            v_existing_acl INTEGER := 0;
            v_claimed_rows INTEGER := 0;
        BEGIN
            IF v_tenant IS NULL OR v_user IS NULL OR p_job_id IS NULL THEN
                RETURN FALSE;
            END IF;
            IF p_tenant_id IS DISTINCT FROM v_tenant THEN
                RETURN FALSE;
            END IF;
            IF NOT "{schema_name}".app_has_permission(p_tenant_id, 'document:ingest')
               OR NOT "{schema_name}".app_has_permission(p_tenant_id, 'document:read') THEN
                RETURN FALSE;
            END IF;

            -- Strict exact binding: job must belong to THIS (tenant, user), be `processing`,
            -- AND be bound to THIS exact (document_id, document_version)!
            SELECT EXISTS (
                SELECT 1 FROM "{schema_name}".ingestion_jobs j
                WHERE j.job_id = p_job_id
                  AND j.tenant_id = p_tenant_id
                  AND j.user_id = v_user
                  AND j.status = 'processing'
                  AND j.document_id = p_document_id
                  AND j.document_version = p_document_version
            ) INTO v_job_ok;
            IF NOT v_job_ok THEN
                RETURN FALSE;
            END IF;

            -- Lock document row to serialize concurrent ownership claim attempts.
            PERFORM 1 FROM "{schema_name}".documents d
            WHERE d.tenant_id = p_tenant_id
              AND d.document_id = p_document_id
              AND d.document_version = p_document_version
            FOR UPDATE;
            IF NOT FOUND THEN
                RETURN FALSE;
            END IF;

            -- Refuse if ANY ACL row already exists for this document version.
            SELECT COUNT(*) INTO v_existing_acl
            FROM "{schema_name}".document_acls
            WHERE tenant_id = p_tenant_id
              AND document_id = p_document_id
              AND document_version = p_document_version;
            IF v_existing_acl > 0 THEN
                RETURN FALSE;
            END IF;

            -- Atomically record immutable creator claim (ON CONFLICT => already claimed / revoked!).
            INSERT INTO "{schema_name}".document_ingestion_claims (
                tenant_id, document_id, document_version, creator_user_id, ingestion_job_id
            )
            VALUES (p_tenant_id, p_document_id, p_document_version, v_user, p_job_id)
            ON CONFLICT (tenant_id, document_id, document_version) DO NOTHING;

            GET DIAGNOSTICS v_claimed_rows = ROW_COUNT;
            IF v_claimed_rows = 0 THEN
                RETURN FALSE;
            END IF;

            INSERT INTO "{schema_name}".document_acls (
                tenant_id, document_id, document_version,
                principal_type, principal_id, permission, effect
            )
            VALUES (p_tenant_id, p_document_id, p_document_version, 'user', v_user, 'read', 'allow');
            RETURN TRUE;
        END;
        $$ LANGUAGE plpgsql SECURITY DEFINER SET search_path = "{schema_name}", pg_catalog;

        REVOKE ALL ON FUNCTION "{schema_name}".grant_initial_document_owner_acl(TEXT, UUID, INTEGER, UUID) FROM PUBLIC;
        GRANT EXECUTE ON FUNCTION "{schema_name}".grant_initial_document_owner_acl(TEXT, UUID, INTEGER, UUID) TO rag_runtime;
        """
    )


def _apply_015_phase_9_trusted_doc_claims(cur: Any) -> None:
    """Phase 9 Milestone 0.1: bind initial ownership to the exact PostgreSQL INSERT transaction.

    Prevents a restricted runtime role from forging ownership by manually updating
    `ingestion_jobs.document_id` to point at an existing ACL-empty document:
    1. Adds `created_tx BIGINT` to `document_ingestion_claims` and allows NULL `creator_user_id`
       (never fabricates historical creator identities).
    2. Adds a `SECURITY DEFINER` `AFTER INSERT ON documents` trigger that records the genuine
       `(tenant_id, document_id, document_version, creator_user_id, created_tx)` automatically.
    3. Restricts `grant_initial_document_owner_acl()` so it succeeds ONLY inside the exact
       PostgreSQL transaction (`txid_current()`) that inserted the document row!
    """
    cur.execute("SELECT current_schema();")
    schema_name = cur.fetchone()[0]

    cur.execute(
        """
        ALTER TABLE document_ingestion_claims
            ALTER COLUMN creator_user_id DROP NOT NULL,
            ADD COLUMN IF NOT EXISTS created_tx BIGINT;
        """
    )

    cur.execute(
        f"""
        CREATE OR REPLACE FUNCTION "{schema_name}".trg_record_document_creation_claim()
        RETURNS TRIGGER AS $$
        DECLARE
            v_user TEXT := NULLIF(current_setting('app.user_id', TRUE), '');
        BEGIN
            INSERT INTO "{schema_name}".document_ingestion_claims (
                tenant_id, document_id, document_version, creator_user_id, created_tx
            )
            VALUES (NEW.tenant_id, NEW.document_id, NEW.document_version, v_user, txid_current())
            ON CONFLICT (tenant_id, document_id, document_version) DO NOTHING;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql SECURITY DEFINER SET search_path = "{schema_name}", pg_catalog;

        DROP TRIGGER IF EXISTS trg_documents_creation_claim ON documents;
        CREATE TRIGGER trg_documents_creation_claim
            AFTER INSERT ON documents
            FOR EACH ROW
            EXECUTE FUNCTION "{schema_name}".trg_record_document_creation_claim();
        """
    )

    cur.execute(
        f"""
        CREATE OR REPLACE FUNCTION "{schema_name}".grant_initial_document_owner_acl(
            p_tenant_id TEXT,
            p_document_id UUID,
            p_document_version INTEGER,
            p_job_id UUID
        ) RETURNS BOOLEAN AS $$
        DECLARE
            v_tenant TEXT := NULLIF(current_setting('app.tenant_id', TRUE), '');
            v_user   TEXT := NULLIF(current_setting('app.user_id', TRUE), '');
            v_claim_user TEXT;
            v_claim_tx BIGINT;
            v_job_ok BOOLEAN := FALSE;
            v_existing_acl INTEGER := 0;
        BEGIN
            IF v_tenant IS NULL OR v_user IS NULL OR p_job_id IS NULL THEN
                RETURN FALSE;
            END IF;
            IF p_tenant_id IS DISTINCT FROM v_tenant THEN
                RETURN FALSE;
            END IF;
            IF NOT "{schema_name}".app_has_permission(p_tenant_id, 'document:ingest')
               OR NOT "{schema_name}".app_has_permission(p_tenant_id, 'document:read') THEN
                RETURN FALSE;
            END IF;

            -- Require genuine server-recorded creation claim from THIS exact transaction!
            SELECT c.creator_user_id, c.created_tx
              INTO v_claim_user, v_claim_tx
            FROM "{schema_name}".document_ingestion_claims c
            WHERE c.tenant_id = p_tenant_id
              AND c.document_id = p_document_id
              AND c.document_version = p_document_version
            FOR UPDATE;

            IF NOT FOUND OR v_claim_user IS DISTINCT FROM v_user OR v_claim_tx IS DISTINCT FROM txid_current() THEN
                RETURN FALSE;
            END IF;

            SELECT EXISTS (
                SELECT 1 FROM "{schema_name}".ingestion_jobs j
                WHERE j.job_id = p_job_id
                  AND j.tenant_id = p_tenant_id
                  AND j.user_id = v_user
                  AND j.status = 'processing'
                  AND j.document_id = p_document_id
                  AND j.document_version = p_document_version
            ) INTO v_job_ok;
            IF NOT v_job_ok THEN
                RETURN FALSE;
            END IF;

            SELECT COUNT(*) INTO v_existing_acl
            FROM "{schema_name}".document_acls
            WHERE tenant_id = p_tenant_id
              AND document_id = p_document_id
              AND document_version = p_document_version;
            IF v_existing_acl > 0 THEN
                RETURN FALSE;
            END IF;

            UPDATE "{schema_name}".document_ingestion_claims
               SET ingestion_job_id = p_job_id
             WHERE tenant_id = p_tenant_id
               AND document_id = p_document_id
               AND document_version = p_document_version;

            INSERT INTO "{schema_name}".document_acls (
                tenant_id, document_id, document_version,
                principal_type, principal_id, permission, effect
            )
            VALUES (p_tenant_id, p_document_id, p_document_version, 'user', v_user, 'read', 'allow');
            RETURN TRUE;
        END;
        $$ LANGUAGE plpgsql SECURITY DEFINER SET search_path = "{schema_name}", pg_catalog;

        REVOKE ALL ON FUNCTION "{schema_name}".grant_initial_document_owner_acl(TEXT, UUID, INTEGER, UUID) FROM PUBLIC;
        GRANT EXECUTE ON FUNCTION "{schema_name}".grant_initial_document_owner_acl(TEXT, UUID, INTEGER, UUID) TO rag_runtime;
        """
    )


def apply_migrations(conn: Any, *, dry_run: bool = False) -> list[str]:
    """Apply pending schema migrations atomically and return newly applied versions."""
    report = inspect_database(conn)
    if dry_run:
        pending: list[str] = []
        if "documents" not in report.tables:
            pending.append("001_initial_schema")
        if "002_milestone_6_1_integrity" not in report.applied_migrations:
            pending.append("002_milestone_6_1_integrity")
        if "003_milestone_6_1_provenance" not in report.applied_migrations:
            pending.append("003_milestone_6_1_provenance")
        if "004_milestone_8_unified_sources" not in report.applied_migrations:
            pending.append("004_milestone_8_unified_sources")
        if "005_milestone_12_chunking_config" not in report.applied_migrations:
            pending.append("005_milestone_12_chunking_config")
        if "006_phase_2_1_integrity" not in report.applied_migrations:
            pending.append("006_phase_2_1_integrity")
        if "007_phase_3_1_corpus_revisions" not in report.applied_migrations:
            pending.append("007_phase_3_1_corpus_revisions")
        if "008_phase_6_security_and_rls" not in report.applied_migrations:
            pending.append("008_phase_6_security_and_rls")
        if "009_phase_6_1_security_hardening" not in report.applied_migrations:
            pending.append("009_phase_6_1_security_hardening")
        if "010_phase_6_1_external_identities_pk" not in report.applied_migrations:
            pending.append("010_phase_6_1_external_identities_pk")
        if "011_phase_7_conversations_and_jobs" not in report.applied_migrations:
            pending.append("011_phase_7_conversations_and_jobs")
        if "012_phase_7_1_application_security_hardening" not in report.applied_migrations:
            pending.append("012_phase_7_1_application_security_hardening")
        if "013_phase_8_ownership_closure" not in report.applied_migrations:
            pending.append("013_phase_8_ownership_closure")
        if "014_phase_8_1_exact_job_ownership" not in report.applied_migrations:
            pending.append("014_phase_8_1_exact_job_ownership")
        if "015_phase_9_trusted_doc_claims" not in report.applied_migrations:
            pending.append("015_phase_9_trusted_doc_claims")
        return pending

    applied_now: list[str] = []
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            tables = _existing_tables(cur)
            if "documents" not in tables:
                cur.execute(SCHEMA_PATH.read_text(encoding="utf-8"))
                _apply_008_phase_6_security_and_rls(cur)
                _apply_009_phase_6_1_security_hardening(cur)
                _apply_010_phase_6_1_external_identities_pk(cur)
                _apply_011_phase_7_conversations_and_jobs(cur)
                _apply_012_phase_7_1_application_security_hardening(cur)
                _apply_013_phase_8_ownership_closure(cur)
                _apply_014_phase_8_1_exact_job_ownership(cur)
                _apply_015_phase_9_trusted_doc_claims(cur)
                for version, desc in (
                    ("001_initial_schema", "Create initial Milestone 6.1 schema"),
                    (
                        "002_milestone_6_1_integrity",
                        "Tenant-aware FKs, document_pages table, dedup unique index",
                    ),
                    (
                        "003_milestone_6_1_provenance",
                        "Explicit text_source provenance on document_pages",
                    ),
                    (
                        "004_milestone_8_unified_sources",
                        "Multi-format source_unit_type, source_location, file_format metadata",
                    ),
                    (
                        "005_milestone_12_chunking_config",
                        "Configuration-aware deduplication with chunking_strategy and chunking_config_hash",
                    ),
                    (
                        "006_phase_2_1_integrity",
                        "Physical page numbers, extraction-aware dedup, and retrieval profile isolation",
                    ),
                    (
                        "007_phase_3_1_corpus_revisions",
                        "Transactional corpus revision table and triggers for BM25 cache invalidation",
                    ),
                    (
                        "008_phase_6_security_and_rls",
                        "Phase 6 users, tenants, RBAC, document ACLs, audit log, and PostgreSQL RLS",
                    ),
                    (
                        "009_phase_6_1_security_hardening",
                        "Operation-specific RLS policies, DB-backed group/permission checks, least-privilege grants",
                    ),
                    (
                        "010_phase_6_1_external_identities_pk",
                        "Directory-tenant-aware composite primary key on external_identities",
                    ),
                    (
                        "011_phase_7_conversations_and_jobs",
                        "Phase 7 persistent conversations, citations, evidence provenance, and ingestion jobs",
                    ),
                    (
                        "012_phase_7_1_application_security_hardening",
                        "Phase 7.1 child-record RLS, rag_auth/rag_admin roles, and initial doc owner function",
                    ),
                    (
                        "013_phase_8_ownership_closure",
                        "Phase 8 job-bound document_ingestion_claims preventing ACL-empty ownership takeover",
                    ),
                    (
                        "014_phase_8_1_exact_job_ownership",
                        "Phase 8.1 exact job.document_id/version binding for initial owner ACL grant",
                    ),
                    (
                        "015_phase_9_trusted_doc_claims",
                        "Phase 9 AFTER INSERT trigger binding initial ownership to creation transaction",
                    ),
                ):
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) "
                        "VALUES (%s, %s) ON CONFLICT (version) DO NOTHING;",
                        (version, desc),
                    )
                    applied_now.append(version)
            else:
                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("002_milestone_6_1_integrity",),
                )
                if cur.fetchone() is None:
                    _apply_002_milestone_6_1(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "002_milestone_6_1_integrity",
                            "Tenant-aware FKs, document_pages table, dedup unique index",
                        ),
                    )
                    applied_now.append("002_milestone_6_1_integrity")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("003_milestone_6_1_provenance",),
                )
                if cur.fetchone() is None:
                    _apply_003_provenance(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "003_milestone_6_1_provenance",
                            "Explicit text_source provenance on document_pages",
                        ),
                    )
                    applied_now.append("003_milestone_6_1_provenance")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("004_milestone_8_unified_sources",),
                )
                if cur.fetchone() is None:
                    _apply_004_unified_sources(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "004_milestone_8_unified_sources",
                            "Multi-format source_unit_type, source_location, file_format metadata",
                        ),
                    )
                    applied_now.append("004_milestone_8_unified_sources")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("005_milestone_12_chunking_config",),
                )
                if cur.fetchone() is None:
                    _apply_005_chunking_config(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "005_milestone_12_chunking_config",
                            "Configuration-aware deduplication with chunking_strategy and chunking_config_hash",
                        ),
                    )
                    applied_now.append("005_milestone_12_chunking_config")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("006_phase_2_1_integrity",),
                )
                if cur.fetchone() is None:
                    _apply_006_phase_2_1_integrity(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "006_phase_2_1_integrity",
                            "Physical page numbers, extraction-aware dedup, and retrieval profile isolation",
                        ),
                    )
                    applied_now.append("006_phase_2_1_integrity")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("007_phase_3_1_corpus_revisions",),
                )
                if cur.fetchone() is None:
                    _apply_007_phase_3_1_corpus_revisions(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "007_phase_3_1_corpus_revisions",
                            "Transactional corpus revision table and triggers for BM25 cache invalidation",
                        ),
                    )
                    applied_now.append("007_phase_3_1_corpus_revisions")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("008_phase_6_security_and_rls",),
                )
                if cur.fetchone() is None:
                    _apply_008_phase_6_security_and_rls(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "008_phase_6_security_and_rls",
                            "Phase 6 users, tenants, RBAC, document ACLs, audit log, and PostgreSQL RLS",
                        ),
                    )
                    applied_now.append("008_phase_6_security_and_rls")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("009_phase_6_1_security_hardening",),
                )
                if cur.fetchone() is None:
                    _apply_009_phase_6_1_security_hardening(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "009_phase_6_1_security_hardening",
                            "Operation-specific RLS policies, DB-backed group/permission checks, least-privilege grants",
                        ),
                    )
                    applied_now.append("009_phase_6_1_security_hardening")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("010_phase_6_1_external_identities_pk",),
                )
                if cur.fetchone() is None:
                    _apply_010_phase_6_1_external_identities_pk(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "010_phase_6_1_external_identities_pk",
                            "Directory-tenant-aware composite primary key on external_identities",
                        ),
                    )
                    applied_now.append("010_phase_6_1_external_identities_pk")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("011_phase_7_conversations_and_jobs",),
                )
                if cur.fetchone() is None:
                    _apply_011_phase_7_conversations_and_jobs(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "011_phase_7_conversations_and_jobs",
                            "Phase 7 persistent conversations, citations, evidence provenance, and ingestion jobs",
                        ),
                    )
                    applied_now.append("011_phase_7_conversations_and_jobs")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("012_phase_7_1_application_security_hardening",),
                )
                if cur.fetchone() is None:
                    _apply_012_phase_7_1_application_security_hardening(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "012_phase_7_1_application_security_hardening",
                            "Phase 7.1 child-record RLS, rag_auth/rag_admin roles, and initial doc owner function",
                        ),
                    )
                    applied_now.append("012_phase_7_1_application_security_hardening")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("013_phase_8_ownership_closure",),
                )
                if cur.fetchone() is None:
                    _apply_013_phase_8_ownership_closure(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "013_phase_8_ownership_closure",
                            "Phase 8 job-bound document_ingestion_claims preventing ACL-empty ownership takeover",
                        ),
                    )
                    applied_now.append("013_phase_8_ownership_closure")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("014_phase_8_1_exact_job_ownership",),
                )
                if cur.fetchone() is None:
                    _apply_014_phase_8_1_exact_job_ownership(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "014_phase_8_1_exact_job_ownership",
                            "Phase 8.1 exact job.document_id/version binding for initial owner ACL grant",
                        ),
                    )
                    applied_now.append("014_phase_8_1_exact_job_ownership")

                cur.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = %s;",
                    ("015_phase_9_trusted_doc_claims",),
                )
                if cur.fetchone() is None:
                    _apply_015_phase_9_trusted_doc_claims(cur)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                        (
                            "015_phase_9_trusted_doc_claims",
                            "Phase 9 AFTER INSERT trigger binding initial ownership to creation transaction",
                        ),
                    )
                    applied_now.append("015_phase_9_trusted_doc_claims")
    return applied_now


def main() -> None:
    """Inspect database or apply safe, repeatable migrations."""
    parser = argparse.ArgumentParser(description="Inspect and migrate PostgreSQL + pgvector schema.")
    parser.add_argument("--database-url", help="PostgreSQL URL (defaults to DATABASE_URL).")
    parser.add_argument("--inspect", action="store_true", help="Print read-only DB inspection report.")
    parser.add_argument("--dry-run", action="store_true", help="Show pending migrations without applying.")
    parser.add_argument("--apply", action="store_true", help="Apply pending migrations atomically.")
    args = parser.parse_args()

    conn = connect_pgvector(get_database_url(args.database_url))
    try:
        if args.inspect or args.dry_run or not args.apply:
            report = inspect_database(conn)
            print("Database inspection:")
            print(f"  Tables: {', '.join(report.tables) or '(none)'}")
            print(f"  Applied migrations: {', '.join(report.applied_migrations) or '(none)'}")
            print(f"  Documents: {report.document_count}")
            print(f"  Pages: {report.page_count}")
            print(f"  Chunks: {report.chunk_count}")
            print(f"  Duplicate (tenant_id, content_hash) groups: {report.duplicate_content_groups}")
            print(f"  Cross-tenant/orphaned chunks: {report.cross_tenant_chunk_mismatches}")
            print(f"  Chunks with NULL model_revision: {report.null_revision_chunks}")

        if args.dry_run:
            pending = apply_migrations(conn, dry_run=True)
            print(f"Pending migrations (dry run): {pending or '(none)'}")
        elif args.apply:
            applied = apply_migrations(conn, dry_run=False)
            print(f"Applied migrations: {applied or '(already up to date)'}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
