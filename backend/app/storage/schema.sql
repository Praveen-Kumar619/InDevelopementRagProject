-- Milestone 6.1 schema for persistent document metadata, source page traceability,
-- and validated pgvector embeddings (all-MiniLM-L6-v2, 384 dimensions).
-- Changing embedding models with a different dimension requires a matching
-- vector column migration rather than mixing model spaces.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS documents (
    tenant_id TEXT NOT NULL CHECK (length(btrim(tenant_id)) > 0),
    document_id UUID NOT NULL,
    document_version INTEGER NOT NULL CHECK (document_version >= 1),
    document_name TEXT NOT NULL,
    file_format TEXT NOT NULL DEFAULT 'pdf',
    content_hash TEXT NOT NULL CHECK (length(btrim(content_hash)) > 0),
    total_pages INTEGER NOT NULL CHECK (total_pages >= 1),
    chunk_size INTEGER NOT NULL DEFAULT 800 CHECK (chunk_size >= 1),
    chunk_overlap INTEGER NOT NULL DEFAULT 150
        CHECK (chunk_overlap >= 0 AND chunk_overlap < chunk_size),
    chunking_strategy TEXT NOT NULL DEFAULT 'fixed',
    chunking_config_hash TEXT NOT NULL DEFAULT '',
    extraction_config_hash TEXT NOT NULL DEFAULT '',
    retrieval_profile TEXT NOT NULL DEFAULT 'default' CHECK (length(btrim(retrieval_profile)) > 0),
    extraction_status TEXT NOT NULL DEFAULT 'complete',
    extraction_warnings TEXT,
    model_name TEXT,
    model_revision TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, document_id, document_version)
);

-- Prevents duplicate compatible ingestion within the same tenant while allowing
-- identical content under different tenants or different index configurations.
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

CREATE INDEX IF NOT EXISTS idx_documents_tenant_hash
    ON documents (tenant_id, content_hash);

CREATE TABLE IF NOT EXISTS document_pages (
    tenant_id TEXT NOT NULL CHECK (length(btrim(tenant_id)) > 0),
    document_id UUID NOT NULL,
    document_version INTEGER NOT NULL CHECK (document_version >= 1),
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    physical_page_number INTEGER,
    raw_text TEXT NOT NULL,
    cleaned_text TEXT NOT NULL,
    text_source TEXT NOT NULL DEFAULT 'extracted'
        CHECK (text_source IN ('extracted', 'reconstructed_legacy_chunks')),
    source_unit_type TEXT NOT NULL DEFAULT 'page',
    source_location TEXT,
    section_title TEXT,
    extraction_method TEXT NOT NULL DEFAULT 'native_pdf',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, document_id, document_version, page_number),
    FOREIGN KEY (tenant_id, document_id, document_version)
        REFERENCES documents (tenant_id, document_id, document_version)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(btrim(tenant_id)) > 0),
    document_id UUID NOT NULL,
    document_version INTEGER NOT NULL CHECK (document_version >= 1),
    document_name TEXT NOT NULL,
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    physical_page_number INTEGER,
    retrieval_profile TEXT NOT NULL DEFAULT 'default' CHECK (length(btrim(retrieval_profile)) > 0),
    file_format TEXT NOT NULL DEFAULT 'pdf',
    source_unit_type TEXT NOT NULL DEFAULT 'page',
    source_location TEXT,
    section_title TEXT,
    text TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_revision TEXT,
    embedding_dimension INTEGER NOT NULL CHECK (embedding_dimension = 384),
    normalized BOOLEAN NOT NULL DEFAULT TRUE,
    token_count INTEGER CHECK (token_count IS NULL OR token_count >= 1),
    truncated BOOLEAN NOT NULL DEFAULT FALSE CHECK (truncated = FALSE),
    embedding vector(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (tenant_id, document_id, document_version, page_number)
        REFERENCES document_pages (tenant_id, document_id, document_version, page_number)
        ON DELETE CASCADE
);

-- Exact cosine search filtered by tenant/model stays fast at small/medium scale.
-- ANN indexes (HNSW / IVFFlat) will be evaluated with recall benchmarks in Phase 8.
CREATE INDEX IF NOT EXISTS idx_chunks_tenant_model
    ON chunks (tenant_id, model_name);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_profile_model
    ON chunks (tenant_id, retrieval_profile, model_name, model_revision);

CREATE INDEX IF NOT EXISTS idx_chunks_document
    ON chunks (tenant_id, document_id, document_version);

-- Phase 3.1: Transactional corpus revision tracking for coherent BM25 cache invalidation.
CREATE TABLE IF NOT EXISTS corpus_revisions (
    tenant_id TEXT NOT NULL CHECK (length(btrim(tenant_id)) > 0),
    retrieval_profile TEXT NOT NULL CHECK (length(btrim(retrieval_profile)) > 0),
    revision BIGINT NOT NULL DEFAULT 0 CHECK (revision >= 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, retrieval_profile)
);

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

DROP TRIGGER IF EXISTS trg_documents_corpus_revision ON documents;
CREATE TRIGGER trg_documents_corpus_revision
    AFTER INSERT OR UPDATE OR DELETE ON documents
    FOR EACH ROW EXECUTE FUNCTION trg_bump_corpus_revision();

DROP TRIGGER IF EXISTS trg_chunks_corpus_revision ON chunks;
CREATE TRIGGER trg_chunks_corpus_revision
    AFTER INSERT OR UPDATE OR DELETE ON chunks
    FOR EACH ROW EXECUTE FUNCTION trg_bump_corpus_revision();
