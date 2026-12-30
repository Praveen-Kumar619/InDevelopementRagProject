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
