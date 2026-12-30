"""Mixed-format batch document ingestion service with bounded memory and summaries."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from app.embeddings.embedder import LocalEmbedder
from app.ingestion.chunkers import ChunkerConfig, chunk_pages_with_strategy
from app.ingestion.document_loader import DocumentLoaderRegistry, default_registry
from app.ingestion.pdf_loader import compute_file_hash
from app.ingestion.text_cleaner import clean_pages
from app.storage.pgvector_store import PgVectorStore, _document_from_pages, require_tenant_id


@dataclass(frozen=True)
class BatchFileStatus:
    """Outcome for a single file processed during batch ingestion."""

    file_name: str
    file_path: str
    status: str  # "indexed", "skipped", "unsupported", "failed"
    source_units: int = 0
    chunks: int = 0
    reason: str | None = None


@dataclass(frozen=True)
class BatchIngestionSummary:
    """Aggregate summary of a mixed-format batch ingestion run."""

    tenant_id: str
    total_discovered: int
    indexed_count: int
    skipped_count: int
    unsupported_count: int
    failed_count: int
    total_source_units: int
    total_chunks: int
    elapsed_seconds: float
    files: tuple[BatchFileStatus, ...]


def discover_files(folder: str | Path, *, recursive: bool = False) -> list[Path]:
    """Deterministically discover regular files in `folder`."""
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")
    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted((p for p in iterator if p.is_file()), key=lambda p: str(p).lower())


def ingest_directory(
    folder: str | Path,
    store: PgVectorStore,
    embedder: LocalEmbedder,
    *,
    tenant_id: str,
    recursive: bool = False,
    registry: DocumentLoaderRegistry | None = None,
    chunker_config: ChunkerConfig | None = None,
    retrieval_profile: str = "default",
    max_files: int = 500,
) -> BatchIngestionSummary:
    """Sequentially ingest a mixed-format directory with continue-on-error semantics."""
    tenant = require_tenant_id(tenant_id)
    if max_files < 1:
        raise ValueError("max_files must be >= 1.")

    active_registry = registry if registry is not None else default_registry()
    cfg = chunker_config or ChunkerConfig(strategy="fixed")

    discovered = discover_files(folder, recursive=recursive)[:max_files]
    t0 = time.perf_counter()

    statuses: list[BatchFileStatus] = []
    indexed_count = 0
    skipped_count = 0
    unsupported_count = 0
    failed_count = 0
    total_units = 0
    total_chunks = 0

    for path in discovered:
        if not active_registry.supports(path):
            unsupported_count += 1
            statuses.append(
                BatchFileStatus(
                    file_name=path.name,
                    file_path=str(path),
                    status="unsupported",
                    reason=f"Unsupported extension '{path.suffix or '(none)'}'",
                )
            )
            continue

        try:
            result = store.ingest_file(
                path,
                embedder,
                tenant_id=tenant,
                size=cfg.chunk_size,
                overlap=cfg.chunk_overlap,
                registry=active_registry,
                chunker_config=cfg,
                retrieval_profile=retrieval_profile,
            )
            if result.status == "indexed":
                indexed_count += 1
            else:
                skipped_count += 1
            total_units += result.page_count
            total_chunks += result.chunk_count
            statuses.append(
                BatchFileStatus(
                    file_name=path.name,
                    file_path=str(path),
                    status=result.status,
                    source_units=result.page_count,
                    chunks=result.chunk_count,
                    reason=result.reason,
                )
            )
        except Exception as error:
            failed_count += 1
            statuses.append(
                BatchFileStatus(
                    file_name=path.name,
                    file_path=str(path),
                    status="failed",
                    reason=str(error),
                )
            )

    elapsed = time.perf_counter() - t0
    return BatchIngestionSummary(
        tenant_id=tenant,
        total_discovered=len(discovered),
        indexed_count=indexed_count,
        skipped_count=skipped_count,
        unsupported_count=unsupported_count,
        failed_count=failed_count,
        total_source_units=total_units,
        total_chunks=total_chunks,
        elapsed_seconds=elapsed,
        files=tuple(statuses),
    )
