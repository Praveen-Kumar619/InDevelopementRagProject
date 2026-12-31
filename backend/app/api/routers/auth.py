"""Authentication and workspace selection endpoints (`/api/v1/auth/*`, `/api/v1/tenants`)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.dependencies import (
    AppContainer,
    get_container,
    get_current_context,
    get_runtime_conn,
    list_user_workspaces,
)
from app.api.schemas import LoginRequest, LoginResponse, TenantSummary, UserMeResponse
from app.security.context import SecurityContext
from app.security.exceptions import AuthenticationError, AuthorizationError
from app.security.repository import SecurityRepository

router = APIRouter(tags=["auth"])


@router.post("/auth/login", response_model=LoginResponse)
def login(
    payload: LoginRequest,
    request: Request,
    container: AppContainer = Depends(get_container),
    conn: Any = Depends(get_runtime_conn),
) -> LoginResponse:
    if container.auth_provider is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local development authentication is not enabled.",
        )
    client_ip = request.client.host if request.client else "unknown"
    container.login_limiter.check(f"{client_ip}:{payload.email.strip().lower()}")

    auth_conn = container.open_auth_connection()
    try:
        auth_repo = SecurityRepository(auth_conn)
        user_id = auth_repo.authenticate_local_password(payload.email, payload.password)
    finally:
        auth_conn.close()

    workspaces = list_user_workspaces(conn, user_id)
    if not workspaces:
        raise AuthorizationError("User has no active workspace memberships.")

    active_tid = (payload.tenant_id or "").strip() or workspaces[0]["tenant_id"]
    ws_map = {w["tenant_id"]: w for w in workspaces}
    if active_tid not in ws_map:
        raise AuthorizationError("User is not a member of the requested workspace.")

    token = container.auth_provider.issue_token(user_id=user_id, email=payload.email.strip().lower())
    active_ws = ws_map[active_tid]
    return LoginResponse(
        access_token=token,
        expires_in=container.settings.jwt_ttl_seconds,
        user_id=user_id,
        email=payload.email.strip().lower(),
        active_tenant_id=active_tid,
        roles=active_ws["roles"],
        permissions=active_ws["permissions"],
        workspaces=[TenantSummary(**w) for w in workspaces],
    )


@router.post("/auth/logout")
def logout() -> dict[str, str]:
    """Client-side credential clearing notice (stateless HS256 JWTs remain valid until expiry)."""
    return {
        "status": "logged_out",
        "note": "Clear the Bearer token client-side. Stateless access tokens remain valid until expiration.",
    }


@router.get("/auth/me", response_model=UserMeResponse)
def get_me(
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> UserMeResponse:
    with conn.cursor() as cur:
        cur.execute("SELECT email FROM users WHERE user_id = %s;", (ctx.user_id,))
        row = cur.fetchone()
    if row is None:
        raise AuthenticationError("User not found.")
    workspaces = list_user_workspaces(conn, ctx.user_id)
    return UserMeResponse(
        user_id=ctx.user_id,
        email=str(row[0]),
        active_tenant_id=ctx.tenant_id,
        roles=sorted(ctx.roles),
        permissions=sorted(p.value for p in ctx.permissions),
        group_ids=sorted(ctx.group_ids),
        auth_provider=ctx.auth_provider,
        workspaces=[TenantSummary(**w) for w in workspaces],
    )


@router.get("/tenants", response_model=list[TenantSummary])
def list_tenants(
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> list[TenantSummary]:
    return [TenantSummary(**w) for w in list_user_workspaces(conn, ctx.user_id)]

