"""Permission-protected security audit log endpoint (`/api/v1/audit/events`)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_current_context, get_runtime_conn
from app.api.schemas import AuditEventOut
from app.security.context import SecurityContext
from app.security.repository import SecurityRepository

router = APIRouter(prefix="/audit", tags=["audit"])


@router.get("/events", response_model=list[AuditEventOut])
def get_audit_events(
    limit: int = Query(default=100, ge=1, le=500),
    event_type: str | None = Query(default=None),
    outcome: str | None = Query(default=None),
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> list[AuditEventOut]:
    sec_repo = SecurityRepository(conn)
    rows = sec_repo.read_audit_events(ctx, limit=limit)
    out: list[AuditEventOut] = []
    for r in rows:
        if event_type and r["event_type"] != event_type:
            continue
        if outcome and r["outcome"] != outcome:
            continue
        out.append(AuditEventOut(**r))
    return out

