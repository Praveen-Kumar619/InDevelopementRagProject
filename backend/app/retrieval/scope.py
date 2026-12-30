"""Shared candidate scope and identity validation for retrieval, grading, and generation."""

from __future__ import annotations

from collections.abc import Sequence

from app.retrieval.vector_search import SearchResult
from app.storage.pgvector_store import TenantIsolationError, require_tenant_id


def validate_candidate_scope(
    candidates: Sequence[SearchResult],
    *,
    tenant_id: str,
    retrieval_profile: str | None = None,
    stage: str = "retrieval",
) -> list[SearchResult]:
    """Fail-closed validation ensuring every candidate belongs to the trusted scope.

    Validates:
    - Non-empty `tenant_id` matching the trusted request `tenant_id`
    - Non-empty `retrieval_profile` matching `retrieval_profile` (when specified)
    - Non-empty stable `chunk_id` and `document_id`
    - Valid `document_version >= 1`
    - Consistent identity metadata across repeated occurrences of the same `chunk_id`
    """
    expected_tenant = require_tenant_id(tenant_id)
    expected_profile = (
        retrieval_profile.strip()
        if isinstance(retrieval_profile, str) and retrieval_profile.strip()
        else None
    )

    seen_identity: dict[str, tuple[str, str, int, str]] = {}
    validated: list[SearchResult] = []
    for item in candidates:
        actual_tenant = item.tenant_id.strip() if isinstance(item.tenant_id, str) else ""
        if not actual_tenant or actual_tenant != expected_tenant:
            raise TenantIsolationError(
                f"Scope violation at {stage}: blocked unauthorized or mismatched tenant data."
            )

        actual_profile = (
            item.retrieval_profile.strip()
            if isinstance(item.retrieval_profile, str)
            else ""
        )
        if expected_profile is not None and actual_profile != expected_profile:
            raise TenantIsolationError(
                f"Scope violation at {stage}: blocked mismatched retrieval_profile data."
            )

        if not isinstance(item.chunk_id, str) or not item.chunk_id.strip():
            raise ValueError(f"Scope violation at {stage}: candidate has empty chunk_id.")
        if not isinstance(item.document_id, str) or not item.document_id.strip():
            raise ValueError(
                f"Scope violation at {stage}: candidate '{item.chunk_id}' has empty document_id."
            )
        if isinstance(item.document_version, bool) or not isinstance(item.document_version, int) or item.document_version < 1:
            raise ValueError(
                f"Scope violation at {stage}: candidate '{item.chunk_id}' has invalid document_version."
            )

        ident = (actual_tenant, item.document_id, item.document_version, actual_profile)
        prev = seen_identity.get(item.chunk_id)
        if prev is not None and prev != ident:
            raise TenantIsolationError(
                f"Scope violation at {stage}: conflicting identity metadata for chunk_id '{item.chunk_id}'."
            )
        seen_identity[item.chunk_id] = ident
        validated.append(item)
    return validated

