"""Persistent PostgreSQL-backed conversation endpoints (`/api/v1/conversations`)."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_current_context, get_runtime_conn
from app.api.schemas import (
    CitationOut,
    ConversationDetailResponse,
    ConversationSummary,
    CreateConversationRequest,
    MessageOut,
)
from app.security.context import Permission, SecurityContext
from app.security.repository import SecurityRepository, rls_transaction

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("", response_model=list[ConversationSummary])
def list_conversations(
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> list[ConversationSummary]:
    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            """
            SELECT conversation_id::text, title, retrieval_profile, created_at, updated_at
            FROM conversations
            WHERE tenant_id = %s AND user_id = %s
            ORDER BY updated_at DESC
            LIMIT 100;
            """,
            (ctx.tenant_id, ctx.user_id),
        )
        rows = cur.fetchall()
    return [
        ConversationSummary(
            conversation_id=r[0],
            title=r[1],
            retrieval_profile=r[2],
            created_at=str(r[3]),
            updated_at=str(r[4]),
        )
        for r in rows
    ]


@router.post("", response_model=ConversationSummary, status_code=status.HTTP_201_CREATED)
def create_conversation(
    payload: CreateConversationRequest,
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> ConversationSummary:
    cid = str(uuid.uuid4())
    profile = (payload.retrieval_profile or "default").strip() or "default"
    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            """
            INSERT INTO conversations (conversation_id, tenant_id, user_id, retrieval_profile, title)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING created_at, updated_at;
            """,
            (cid, ctx.tenant_id, ctx.user_id, profile, payload.title.strip()),
        )
        created_at, updated_at = cur.fetchone()
    return ConversationSummary(
        conversation_id=cid,
        title=payload.title.strip(),
        retrieval_profile=profile,
        created_at=str(created_at),
        updated_at=str(updated_at),
    )


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation(
    conversation_id: str,
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> ConversationDetailResponse:
    sec_repo = SecurityRepository(conn)
    try:
        allowed_resources = (
            sec_repo.resolve_authorized_document_versions(ctx)
            if ctx.has_permission(Permission.DOCUMENT_READ)
            else frozenset()
        )
    except Exception:
        allowed_resources = frozenset()

    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            """
            SELECT conversation_id::text, title, retrieval_profile, created_at, updated_at
            FROM conversations
            WHERE conversation_id = %s AND tenant_id = %s AND user_id = %s;
            """,
            (conversation_id, ctx.tenant_id, ctx.user_id),
        )
        c_row = cur.fetchone()
        if c_row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

        cur.execute(
            """
            SELECT message_id::text, role, content, status, verification_status,
                   latency_ms, retrieval_attempts, created_at
            FROM conversation_messages
            WHERE conversation_id = %s AND tenant_id = %s AND user_id = %s
            ORDER BY created_at ASC;
            """,
            (conversation_id, ctx.tenant_id, ctx.user_id),
        )
        msg_rows = cur.fetchall()

        messages: list[MessageOut] = []
        for m in msg_rows:
            mid, role, content, m_status, v_status, latency, attempts, created_at = m
            suppressed = False
            citations: list[CitationOut] = []
            if role == "assistant":
                cur.execute(
                    """
                    SELECT document_id::text, document_version
                    FROM message_evidence_resources
                    WHERE message_id = %s AND tenant_id = %s;
                    """,
                    (mid, ctx.tenant_id),
                )
                ev_resources = {(str(r[0]), int(r[1])) for r in cur.fetchall()}
                if ev_resources and not ev_resources.issubset(allowed_resources):
                    # Permission revocation: suppress previously saved protected answer!
                    suppressed = True
                    content = "[Content suppressed because your access to one or more source documents was revoked.]"
                    citations = []
                else:
                    cur.execute(
                        """
                        SELECT label, document_id::text, document_version, document_name,
                               page_number, physical_page_number, source_location, file_format, excerpt
                        FROM message_citations
                        WHERE message_id = %s AND tenant_id = %s
                        ORDER BY id ASC;
                        """,
                        (mid, ctx.tenant_id),
                    )
                    citations = [
                        CitationOut(
                            label=r[0],
                            document_id=r[1],
                            document_version=int(r[2]),
                            document_name=r[3],
                            page_number=int(r[4]),
                            physical_page_number=int(r[5]) if r[5] is not None else None,
                            source_location=r[6],
                            file_format=r[7],
                            excerpt=r[8],
                        )
                        for r in cur.fetchall()
                    ]
            messages.append(
                MessageOut(
                    message_id=mid,
                    role=role,
                    content=content,
                    status=m_status,
                    verification_status=v_status,
                    latency_ms=float(latency),
                    retrieval_attempts=int(attempts),
                    suppressed=suppressed,
                    citations=citations,
                    created_at=str(created_at),
                )
            )

    return ConversationDetailResponse(
        conversation_id=c_row[0],
        title=c_row[1],
        retrieval_profile=c_row[2],
        messages=messages,
        created_at=str(c_row[3]),
        updated_at=str(c_row[4]),
    )


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: str,
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> None:
    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            """
            DELETE FROM conversations
            WHERE conversation_id = %s AND tenant_id = %s AND user_id = %s;
            """,
            (conversation_id, ctx.tenant_id, ctx.user_id),
        )
        if not cur.rowcount:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

