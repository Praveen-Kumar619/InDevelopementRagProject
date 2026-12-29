-- Milestone 6 schema for persistent document metadata and pgvector embeddings.
-- Designed for sentence-transformers/all-MiniLM-L6-v2 (384 dimensions).
-- Changing embedding models requires matching the vector column dimension and
-- avoiding mixed model spaces during retrieval.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    document_id UUID NOT NULL,
    document_version INTEGER NOT NULL CHECK (document_version >= 1),
    tenant_id TEXT NOT NULL,
    document_name TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    total_pages INTEGER NOT NULL CHECK (total_pages >= 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (document_id, document_version)
);

-- Supports future per-tenant deduplication without cross-tenant leakage.
CREATE INDEX IF NOT EXISTS idx_documents_tenant_hash
    ON documents (tenant_id, content_hash);

CREATE INDEX IF NOT EXISTS idx_documents_tenant_id
    ON documents (tenant_id, document_id);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id UUID NOT NULL,
    document_version INTEGER NOT NULL,
    tenant_id TEXT NOT NULL,
    document_name TEXT NOT NULL,
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    text TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_revision TEXT,
    embedding_dimension INTEGER NOT NULL CHECK (embedding_dimension = 384),
    normalized BOOLEAN NOT NULL DEFAULT TRUE,
    token_count INTEGER CHECK (token_count IS NULL OR token_count >= 1),
    embedding vector(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (document_id, document_version)
        REFERENCES documents (document_id, document_version)
        ON DELETE CASCADE
);

-- Exact cosine search filtered by tenant/model stays fast at small/medium scale.
-- ANN indexes (HNSW / IVFFlat) will be evaluated with recall benchmarks in Phase 8.
CREATE INDEX IF NOT EXISTS idx_chunks_tenant_model
    ON chunks (tenant_id, model_name);

CREATE INDEX IF NOT EXISTS idx_chunks_document
    ON chunks (document_id, document_version);

