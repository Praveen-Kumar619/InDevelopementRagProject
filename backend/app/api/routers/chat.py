"""Secure Agentic Chat endpoint (`/api/v1/chat/query`) backed by genuine LangGraph."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import (
    AppContainer,
    get_container,
    get_current_context,
    get_runtime_conn,
)
from app.api.schemas import (
    ChatQueryRequest,
    ChatQueryResponse,
    CitationOut,
    ProgressStep,
)
from app.security.context import Permission, SecurityContext
from app.security.repository import SecurityRepository, rls_transaction

router = APIRouter(prefix="/chat", tags=["chat"])

# Safe operational stage labels (never expose raw chain-of-thought or private reasoning).
_SAFE_NODE_LABELS = {
    "analyze_query": "Analyzing query",
    "rewrite_query": "Refining search query",
    "route_retrieval": "Selecting retrieval strategy",
    "retrieve_evidence": "Searching authorized documents",
    "conditional_rerank": "Reranking authorized evidence",
    "grade_evidence": "Evaluating retrieved evidence",
    "check_sufficiency": "Checking evidence sufficiency",
    "plan_corrective_retrieval": "Retrying retrieval",
    "generate_answer": "Generating grounded answer",
    "validate_answer": "Verifying answer & citations",
    "finalize": "Preparing response",
}


@router.post("/query", response_model=ChatQueryResponse)
def chat_query(
    payload: ChatQueryRequest,
    ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
    conn: Any = Depends(get_runtime_conn),
) -> ChatQueryResponse:
    ctx.require_permission(Permission.QUERY_EXECUTE, action="query:execute")
    ctx.require_permission(Permission.DOCUMENT_READ, action="document:read")
    profile = (payload.retrieval_profile or container.settings.retrieval_profile).strip() or "default"

    conv_id = payload.conversation_id
    prior_history: list[dict[str, str]] = []
    inherited_resources: set[tuple[str, int]] = set()
    if conv_id:
        with rls_transaction(conn, ctx) as cur:
            cur.execute(
                "SELECT conversation_id::text FROM conversations WHERE conversation_id = %s AND tenant_id = %s AND user_id = %s;",
                (conv_id, ctx.tenant_id, ctx.user_id),
            )
            if cur.fetchone() is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    else:
        conv_id = str(uuid.uuid4())
        title = payload.query.strip()[:60] or "New Conversation"
        with rls_transaction(conn, ctx) as cur:
            cur.execute(
                """
                INSERT INTO conversations (conversation_id, tenant_id, user_id, retrieval_profile, title)
                VALUES (%s, %s, %s, %s, %s);
                """,
                (conv_id, ctx.tenant_id, ctx.user_id, profile, title),
            )

    if not container.chat_semaphore.acquire(timeout=15.0):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service is busy. Please retry shortly.",
        )
    try:
        # Refresh authorization & load prior history AFTER semaphore wait so revocations
        # occurring while queued can NEVER leak stale history into model execution!
        sec_repo = SecurityRepository(conn)
        allowed_now = sec_repo.resolve_authorized_document_versions(ctx)
        with rls_transaction(conn, ctx) as cur:
            cur.execute(
                """
                SELECT message_id::text, role, content, status
                FROM conversation_messages
                WHERE conversation_id = %s AND tenant_id = %s AND user_id = %s
                ORDER BY created_at DESC
                LIMIT 12;
                """,
                (conv_id, ctx.tenant_id, ctx.user_id),
            )
            recent_rows = list(reversed(cur.fetchall()))
            for mid, role, content, m_status in recent_rows:
                if role == "assistant":
                    if m_status not in ("answered", "partial_answer"):
                        continue
                    cur.execute(
                        """
                        SELECT document_id::text, document_version
                        FROM message_evidence_resources
                        WHERE message_id = %s AND tenant_id = %s;
                        """,
                        (mid, ctx.tenant_id),
                    )
                    ev_res = {(str(r[0]), int(r[1])) for r in cur.fetchall()}
                    if ev_res and not ev_res.issubset(allowed_now):
                        continue
                    inherited_resources.update(ev_res)
                prior_history.append({"role": str(role), "content": str(content)[:300]})

        svc = container.build_secure_agentic_service(conn, profile=profile)
        res = svc.ask(
            payload.query,
            ctx=ctx,
            retrieval_profile=profile,
            thread_id=conv_id,
            history_override=prior_history,
        )
    finally:
        container.chat_semaphore.release()

    user_msg_id = str(uuid.uuid4())
    asst_msg_id = str(uuid.uuid4())
    citations_out = [
        CitationOut(
            label=c.label,
            document_id=c.document_id,
            document_version=int(c.document_version),
            document_name=c.document_name,
            page_number=int(c.page_number),
            physical_page_number=int(c.physical_page_number) if c.physical_page_number is not None else None,
            source_location=c.source_location,
            file_format=c.file_format,
            excerpt="",
        )
        for c in (res.citations or ())
    ]
    # Propagate historical provenance + current generation context + citations!
    influencing_resources = (
        {(r.document_id, int(r.document_version)) for r in (res.generation_context_evidence or ())}
        | {(c.document_id, int(c.document_version)) for c in (res.citations or ())}
        | inherited_resources
    )

    # Final pre-persistence authorization check across ALL current & inherited provenance!
    final_answer_text = res.answer
    final_status_val = res.status.value
    if influencing_resources:
        allowed_final = SecurityRepository(conn).resolve_authorized_document_versions(ctx)
        if not influencing_resources.issubset(allowed_final):
            final_answer_text = "I do not have enough authorized information to answer that question."
            final_status_val = "insufficient_evidence"
            citations_out = []

    # Persist user message + authorized assistant answer (suppressed answers are NOT saved with protected text!).
    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            """
            INSERT INTO conversation_messages (message_id, conversation_id, tenant_id, user_id, role, content, status, verification_status)
            VALUES (%s, %s, %s, %s, 'user', %s, 'received', 'n/a');
            """,
            (user_msg_id, conv_id, ctx.tenant_id, ctx.user_id, payload.query.strip()),
        )
        cur.execute(
            """
            INSERT INTO conversation_messages (
                message_id, conversation_id, tenant_id, user_id, role, content,
                status, verification_status, latency_ms, retrieval_attempts
            )
            VALUES (%s, %s, %s, %s, 'assistant', %s, %s, %s, %s, %s);
            """,
            (
                asst_msg_id,
                conv_id,
                ctx.tenant_id,
                ctx.user_id,
                final_answer_text,
                final_status_val,
                res.verification_status.value,
                float(res.total_ms),
                int(res.retrieval_attempts),
            ),
        )
        for c in citations_out:
            cur.execute(
                """
                INSERT INTO message_citations (
                    message_id, conversation_id, tenant_id, label, document_id, document_version,
                    document_name, page_number, physical_page_number, source_location, file_format, excerpt
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    asst_msg_id,
                    conv_id,
                    ctx.tenant_id,
                    c.label,
                    c.document_id,
                    c.document_version,
                    c.document_name,
                    c.page_number,
                    c.physical_page_number,
                    c.source_location,
                    c.file_format,
                    c.excerpt,
                ),
            )
        for doc_id, doc_ver in sorted(influencing_resources):
            cur.execute(
                """
                INSERT INTO message_evidence_resources (message_id, tenant_id, document_id, document_version)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT DO NOTHING;
                """,
                (asst_msg_id, ctx.tenant_id, doc_id, doc_ver),
            )
        cur.execute(
            "UPDATE conversations SET updated_at = NOW() WHERE conversation_id = %s;",
            (conv_id,),
        )

    progress = [
        ProgressStep(
            stage=_SAFE_NODE_LABELS.get(ev["node"], ev["node"]),
            duration_ms=float(ev.get("duration_ms", 0.0)),
        )
        for ev in (res.trace or ())
    ]
    return ChatQueryResponse(
        conversation_id=conv_id,
        message_id=asst_msg_id,
        answer=final_answer_text,
        status=final_status_val,
        verification_status=res.verification_status.value,
        abstained=(final_status_val == "insufficient_evidence"),
        citations=citations_out,
        latency_ms=float(res.total_ms),
        retrieval_attempts=int(res.retrieval_attempts),
        selected_mode=res.selected_mode,
        execution_profile=container.settings.execution_profile,
        progress_steps=progress,
    )

