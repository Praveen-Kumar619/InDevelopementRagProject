"""Secure document upload, durable ingestion jobs, listing, source viewer & deletion."""

from __future__ import annotations

import os
import re
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status

from app.api.dependencies import (
    AppContainer,
    get_container,
    get_current_context,
    get_runtime_conn,
)
from app.api.schemas import (
    DocumentPageResponse,
    DocumentSummary,
    IngestionJobOut,
)
from app.security.context import Permission, SecurityContext
from app.security.exceptions import ResourceAccessDeniedError
from app.security.repository import SecurityRepository, rls_transaction
from app.storage.pgvector_store import PgVectorStore

router = APIRouter(tags=["documents"])

_ALLOWED_EXTENSIONS = frozenset({".pdf", ".docx", ".txt"})
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(raw: str | None) -> str:
    base = Path(raw or "upload.txt").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._") or "upload.txt"
    return cleaned[:160]


def _run_ingestion_job(
    container: AppContainer,
    ctx: SecurityContext,
    job_id: str,
    temp_dir: str,
    file_path: Path,
    retrieval_profile: str,
    grant_owner_read: bool,
) -> None:
    if not container.ingest_semaphore.acquire(timeout=60.0):
        conn = container.open_runtime_connection()
        try:
            with rls_transaction(conn, ctx) as cur:
                cur.execute(
                    "UPDATE ingestion_jobs SET status = 'failed', error_message = 'Ingestion queue busy.', updated_at = NOW() WHERE job_id = %s;",
                    (job_id,),
                )
        finally:
            conn.close()
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
        return

    conn = container.open_runtime_connection()
    try:
        # Revalidate uploader identity, tenant membership & ingest permission before work starts!
        sec_repo = SecurityRepository(conn)
        fresh_ctx = sec_repo.refresh_security_context(ctx)
        fresh_ctx.require_permission(Permission.DOCUMENT_INGEST, action="document:ingest")

        with rls_transaction(conn, fresh_ctx) as cur:
            cur.execute(
                "UPDATE ingestion_jobs SET status = 'processing', updated_at = NOW() WHERE job_id = %s;",
                (job_id,),
            )
        store = PgVectorStore(conn)
        embedder = container.get_embedder()
        # Single atomic transaction: ingest doc + bind job + grant initial owner ACL + complete job.
        # Duplicates (`status == 'skipped'`) NEVER trigger initial ownership assignment!
        with rls_transaction(conn, fresh_ctx) as cur:
            res = store.ingest_file(
                file_path,
                embedder,
                tenant_id=fresh_ctx.tenant_id,
                retrieval_profile=retrieval_profile,
            )
            if res.status == "indexed":
                cur.execute(
                    """
                    UPDATE ingestion_jobs
                    SET document_id = %s, document_version = %s, updated_at = NOW()
                    WHERE job_id = %s;
                    """,
                    (res.document_id, res.document_version, job_id),
                )
                if grant_owner_read and fresh_ctx.has_permission(Permission.DOCUMENT_READ):
                    cur.execute(
                        "SELECT grant_initial_document_owner_acl(%s, %s::uuid, %s, %s::uuid);",
                        (fresh_ctx.tenant_id, res.document_id, res.document_version, job_id),
                    )
                    if not bool(cur.fetchone()[0]):
                        raise RuntimeError("Initial document ownership claim was denied.")
            cur.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'completed', document_id = %s, document_version = %s, updated_at = NOW()
                WHERE job_id = %s;
                """,
                (
                    res.document_id if res.status == "indexed" else None,
                    res.document_version if res.status == "indexed" else None,
                    job_id,
                ),
            )
        sec_repo.audit.record(
            event_type="document.ingested",
            outcome="success",
            reason_code=res.status,
            actor_user_id=fresh_ctx.user_id,
            tenant_id=fresh_ctx.tenant_id,
            target_resource_type="document",
            target_resource_id=f"{res.document_id}:v{res.document_version}",
            correlation_id=fresh_ctx.correlation_id,
        )
    except Exception as exc:
        with rls_transaction(conn, ctx) as cur:
            cur.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'failed', error_message = %s, updated_at = NOW()
                WHERE job_id = %s;
                """,
                (f"{type(exc).__name__}: ingestion failed", job_id),
            )
    finally:
        conn.close()
        container.ingest_semaphore.release()
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


@router.post("/documents/upload", response_model=IngestionJobOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    file: UploadFile = File(...),
    retrieval_profile: str = Form(default="default"),
    grant_owner_read: bool = Form(default=True),
    ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
    conn: Any = Depends(get_runtime_conn),
) -> IngestionJobOut:
    ctx.require_permission(Permission.DOCUMENT_INGEST, action="document:ingest")
    safe_name = _sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'. Allowed: .pdf, .docx, .txt",
        )
    data = await file.read(container.settings.upload_max_bytes + 1)
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(data) > container.settings.upload_max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded file exceeds configured size limit.",
        )

    temp_dir = tempfile.mkdtemp(prefix="rag_upload_")
    target = Path(temp_dir) / safe_name
    target.write_bytes(data)

    job_id = str(uuid.uuid4())
    profile = retrieval_profile.strip() or container.settings.retrieval_profile
    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            """
            INSERT INTO ingestion_jobs (job_id, tenant_id, user_id, filename, file_format, retrieval_profile, status)
            VALUES (%s, %s, %s, %s, %s, %s, 'queued')
            RETURNING created_at, updated_at;
            """,
            (job_id, ctx.tenant_id, ctx.user_id, safe_name, ext.lstrip("."), profile),
        )
        created_at, updated_at = cur.fetchone()

    worker = threading.Thread(
        target=_run_ingestion_job,
        args=(container, ctx, job_id, temp_dir, target, profile, grant_owner_read),
        daemon=True,
    )
    worker.start()

    return IngestionJobOut(
        job_id=job_id,
        filename=safe_name,
        file_format=ext.lstrip("."),
        retrieval_profile=profile,
        status="queued",
        created_at=str(created_at),
        updated_at=str(updated_at),
    )


@router.get("/ingestion/jobs/{job_id}", response_model=IngestionJobOut)
def get_ingestion_job(
    job_id: str,
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> IngestionJobOut:
    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            """
            SELECT job_id::text, filename, file_format, retrieval_profile, status,
                   document_id::text, document_version, error_message, created_at, updated_at
            FROM ingestion_jobs
            WHERE job_id = %s AND tenant_id = %s;
            """,
            (job_id, ctx.tenant_id),
        )
        row = cur.fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion job not found.")
    return IngestionJobOut(
        job_id=row[0],
        filename=row[1],
        file_format=row[2],
        retrieval_profile=row[3],
        status=row[4],
        document_id=row[5],
        document_version=int(row[6]) if row[6] is not None else None,
        error_message=row[7],
        created_at=str(row[8]),
        updated_at=str(row[9]),
    )


@router.get("/documents", response_model=list[DocumentSummary])
def list_documents(
    search: str | None = Query(default=None, max_length=120),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> list[DocumentSummary]:
    if not ctx.has_permission(Permission.DOCUMENT_READ):
        return []
    sec_repo = SecurityRepository(conn)
    allowed = sec_repo.resolve_authorized_document_versions(ctx)
    if not allowed:
        return []
    doc_ids = [d for d, _v in sorted(allowed)]
    doc_vers = [v for _d, v in sorted(allowed)]
    pattern = f"%{(search or '').strip()}%"
    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            """
            SELECT
                d.document_id::text,
                d.document_name,
                d.document_version,
                d.file_format,
                d.total_pages,
                (
                    SELECT COUNT(*) FROM chunks c
                    WHERE c.tenant_id = d.tenant_id
                      AND c.document_id = d.document_id
                      AND c.document_version = d.document_version
                ) AS chunk_count,
                d.extraction_status,
                d.retrieval_profile
            FROM documents d
            JOIN unnest(%s::uuid[], %s::int[]) AS auth(doc_id, doc_ver)
              ON d.document_id = auth.doc_id
             AND d.document_version = auth.doc_ver
            WHERE d.tenant_id = %s
              AND d.document_name ILIKE %s
            ORDER BY d.document_name ASC, d.document_version DESC
            LIMIT %s OFFSET %s;
            """,
            (doc_ids, doc_vers, ctx.tenant_id, pattern, limit, offset),
        )
        rows = cur.fetchall()
    return [
        DocumentSummary(
            document_id=r[0],
            document_name=r[1],
            document_version=int(r[2]),
            file_format=r[3],
            total_pages=int(r[4]),
            chunk_count=int(r[5]),
            extraction_status=r[6],
            retrieval_profile=r[7],
            visibility="authorized",
        )
        for r in rows
    ]


@router.get("/documents/{document_id}/versions/{version}/pages/{page_number}", response_model=DocumentPageResponse)
def get_document_page(
    document_id: str,
    version: int,
    page_number: int,
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> DocumentPageResponse:
    sec_repo = SecurityRepository(conn)
    sec_repo.require_document_read(ctx, document_id, document_version=version)
    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            """
            SELECT d.document_name, d.file_format, p.page_number, p.physical_page_number,
                   p.source_location, p.cleaned_text
            FROM document_pages p
            JOIN documents d
              ON d.tenant_id = p.tenant_id
             AND d.document_id = p.document_id
             AND d.document_version = p.document_version
            WHERE p.tenant_id = %s
              AND p.document_id = %s
              AND p.document_version = %s
              AND p.page_number = %s;
            """,
            (ctx.tenant_id, document_id, version, page_number),
        )
        row = cur.fetchone()
    if row is None:
        raise ResourceAccessDeniedError("Requested page is not accessible or does not exist.")
    return DocumentPageResponse(
        document_id=document_id,
        document_version=version,
        document_name=row[0],
        file_format=row[1],
        page_number=int(row[2]),
        physical_page_number=int(row[3]) if row[3] is not None else None,
        source_location=row[4],
        text=row[5] or "",
    )


@router.delete("/documents/{document_id}", status_code=status.HTTP_200_OK)
def delete_document(
    document_id: str,
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> dict[str, Any]:
    ctx.require_permission(Permission.DOCUMENT_DELETE, action="document:delete")
    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            "DELETE FROM documents WHERE tenant_id = %s AND document_id = %s;",
            (ctx.tenant_id, document_id),
        )
        deleted = int(cur.rowcount or 0)
    SecurityRepository(conn).audit.record(
        event_type="document.deleted",
        outcome="success",
        reason_code="deleted" if deleted else "not_found",
        actor_user_id=ctx.user_id,
        tenant_id=ctx.tenant_id,
        target_resource_type="document",
        target_resource_id=document_id,
        correlation_id=ctx.correlation_id,
    )
    return {"document_id": document_id, "deleted_versions": deleted}

