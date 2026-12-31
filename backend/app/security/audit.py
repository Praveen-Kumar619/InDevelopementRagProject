"""Privacy-conscious, append-oriented security audit logging (never logs secrets/content)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

# Sensitive keys stripped defensively before persisting/returning audit metadata.
_REDACTED_KEYS = frozenset(
    {
        "password",
        "password_hash",
        "token",
        "access_token",
        "jwt",
        "secret",
        "signing_key",
        "authorization",
        "raw_text",
        "context",
        "generation_context",
        "answer",
    }
)


def _sanitize_details(details: dict[str, Any] | None) -> dict[str, Any]:
    if not details:
        return {}
    clean: dict[str, Any] = {}
    for k, v in details.items():
        if k.lower() in _REDACTED_KEYS:
            clean[k] = "[REDACTED]"
        elif isinstance(v, str) and len(v) > 200:
            clean[k] = v[:200] + "...[truncated]"
        else:
            clean[k] = v
    return clean


@dataclass(frozen=True)
class AuditEvent:
    """Structured UTC security audit event."""

    event_type: str
    outcome: str  # "success" | "denied" | "error"
    reason_code: str
    actor_user_id: str | None = None
    tenant_id: str | None = None
    target_resource_type: str | None = None
    target_resource_id: str | None = None
    correlation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    details: dict[str, Any] = field(default_factory=dict)


class AuditLogger:
    """Records sanitized security audit events to PostgreSQL (and optional in-memory sink)."""

    def __init__(self, connection: Any | None = None) -> None:
        self._conn = connection
        self.events: list[AuditEvent] = []

    def record(
        self,
        *,
        event_type: str,
        outcome: str,
        reason_code: str,
        actor_user_id: str | None = None,
        tenant_id: str | None = None,
        target_resource_type: str | None = None,
        target_resource_id: str | None = None,
        correlation_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        safe_details = _sanitize_details(details)
        ev = AuditEvent(
            event_type=event_type,
            outcome=outcome,
            reason_code=reason_code,
            actor_user_id=actor_user_id,
            tenant_id=tenant_id,
            target_resource_type=target_resource_type,
            target_resource_id=target_resource_id,
            correlation_id=correlation_id or uuid.uuid4().hex[:16],
            details=safe_details,
        )
        self.events.append(ev)
        if self._conn is not None:
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO security_audit_events (
                        event_id, event_type, outcome, reason_code,
                        actor_user_id, tenant_id, target_resource_type,
                        target_resource_id, correlation_id, details_json
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb);
                    """,
                    (
                        ev.event_id,
                        ev.event_type,
                        ev.outcome,
                        ev.reason_code,
                        ev.actor_user_id,
                        ev.tenant_id,
                        ev.target_resource_type,
                        ev.target_resource_id,
                        ev.correlation_id,
                        json.dumps(ev.details),
                    ),
                )
        return ev

