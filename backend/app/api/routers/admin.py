"""Administrative RBAC, user, group & document ACL endpoints using restricted `rag_admin` conn."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, status

from app.api.dependencies import AppContainer, get_container, get_current_context, get_runtime_conn
from app.api.schemas import (
    AssignRoleRequest,
    CreateGroupRequest,
    DocumentACLEntry,
    DocumentACLRequest,
    GroupMemberRequest,
)
from app.security.context import ROLE_PERMISSIONS, Permission, SecurityContext
from app.security.exceptions import AuthorizationError
from app.security.repository import SecurityRepository, rls_transaction

router = APIRouter(tags=["admin"])


@router.get("/roles")
def list_roles(ctx: SecurityContext = Depends(get_current_context)) -> list[dict[str, Any]]:
    ctx.require_permission(Permission.TENANT_MEMBERSHIP_MANAGE, action="tenant:membership:manage")
    return [
        {"role_name": name, "permissions": sorted(p.value for p in perms)}
        for name, perms in sorted(ROLE_PERMISSIONS.items())
    ]


@router.get("/users")
def list_users(
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> list[dict[str, Any]]:
    ctx.require_permission(Permission.TENANT_MEMBERSHIP_MANAGE, action="tenant:membership:manage")
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT u.user_id, u.email, u.is_active, m.is_active
            FROM tenant_memberships m
            JOIN users u ON u.user_id = m.user_id
            WHERE m.tenant_id = %s
            ORDER BY u.email ASC;
            """,
            (ctx.tenant_id,),
        )
        users = []
        for uid, email, u_active, m_active in cur.fetchall():
            cur.execute(
                "SELECT role_name FROM membership_roles WHERE tenant_id = %s AND user_id = %s ORDER BY role_name;",
                (ctx.tenant_id, uid),
            )
            roles = [str(r[0]) for r in cur.fetchall()]
            cur.execute(
                "SELECT group_id FROM group_memberships WHERE tenant_id = %s AND user_id = %s ORDER BY group_id;",
                (ctx.tenant_id, uid),
            )
            groups = [str(r[0]) for r in cur.fetchall()]
            users.append(
                {
                    "user_id": str(uid),
                    "email": str(email),
                    "is_active": bool(u_active),
                    "membership_active": bool(m_active),
                    "roles": roles,
                    "groups": groups,
                }
            )
        return users


@router.post("/users/{user_id}/roles", status_code=status.HTTP_200_OK)
def assign_user_role(
    user_id: str,
    payload: AssignRoleRequest,
    ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    admin_conn = container.open_admin_connection()
    try:
        SecurityRepository(admin_conn).assign_role(
            ctx,
            target_user_id=user_id,
            target_tenant_id=ctx.tenant_id,
            role_name=payload.role_name,
        )
    finally:
        admin_conn.close()
    return {"status": "assigned", "user_id": user_id, "role_name": payload.role_name}


@router.delete("/users/{user_id}/roles/{role_name}", status_code=status.HTTP_200_OK)
def revoke_user_role(
    user_id: str,
    role_name: str,
    ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    ctx.require_permission(Permission.TENANT_ROLE_ASSIGN, action="tenant:role:assign")
    if ctx.user_id == user_id:
        raise AuthorizationError("Self-modification of own roles is prohibited.")
    admin_conn = container.open_admin_connection()
    try:
        with admin_conn.transaction():
            with admin_conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM membership_roles WHERE tenant_id = %s AND user_id = %s AND role_name = %s;",
                    (ctx.tenant_id, user_id, role_name),
                )
                deleted = int(cur.rowcount or 0)
        SecurityRepository(admin_conn).audit.record(
            event_type="role.revoked",
            outcome="success",
            reason_code=role_name,
            actor_user_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            target_resource_type="user",
            target_resource_id=user_id,
            correlation_id=ctx.correlation_id,
        )
    finally:
        admin_conn.close()
    return {"status": "revoked" if deleted else "not_found", "deleted": deleted}


@router.get("/groups")
def list_groups(
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> list[dict[str, str]]:
    ctx.require_permission(Permission.TENANT_MEMBERSHIP_MANAGE, action="tenant:membership:manage")
    with conn.cursor() as cur:
        cur.execute(
            "SELECT group_id, display_name FROM groups WHERE tenant_id = %s ORDER BY group_id;",
            (ctx.tenant_id,),
        )
        return [{"group_id": str(r[0]), "display_name": str(r[1])} for r in cur.fetchall()]


@router.post("/groups", status_code=status.HTTP_201_CREATED)
def create_group(
    payload: CreateGroupRequest,
    ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    ctx.require_permission(Permission.TENANT_MEMBERSHIP_MANAGE, action="tenant:membership:manage")
    admin_conn = container.open_admin_connection()
    try:
        SecurityRepository(admin_conn).add_group(ctx.tenant_id, payload.group_id.strip(), payload.display_name.strip())
    finally:
        admin_conn.close()
    return {"group_id": payload.group_id.strip(), "display_name": payload.display_name.strip()}


@router.post("/groups/{group_id}/members", status_code=status.HTTP_200_OK)
def add_group_member(
    group_id: str,
    payload: GroupMemberRequest,
    ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    ctx.require_permission(Permission.TENANT_MEMBERSHIP_MANAGE, action="tenant:membership:manage")
    admin_conn = container.open_admin_connection()
    try:
        SecurityRepository(admin_conn).add_user_to_group(ctx.tenant_id, group_id, payload.user_id.strip())
    finally:
        admin_conn.close()
    return {"status": "added", "group_id": group_id, "user_id": payload.user_id.strip()}


@router.delete("/groups/{group_id}/members/{user_id}", status_code=status.HTTP_200_OK)
def remove_group_member(
    group_id: str,
    user_id: str,
    ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    ctx.require_permission(Permission.TENANT_MEMBERSHIP_MANAGE, action="tenant:membership:manage")
    admin_conn = container.open_admin_connection()
    try:
        with admin_conn.transaction():
            with admin_conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM group_memberships WHERE tenant_id = %s AND group_id = %s AND user_id = %s;",
                    (ctx.tenant_id, group_id, user_id),
                )
                deleted = int(cur.rowcount or 0)
    finally:
        admin_conn.close()
    return {"status": "removed" if deleted else "not_found", "deleted": deleted}


@router.get("/documents/{document_id}/acl", response_model=list[DocumentACLEntry])
def list_document_acls(
    document_id: str,
    ctx: SecurityContext = Depends(get_current_context),
    conn: Any = Depends(get_runtime_conn),
) -> list[DocumentACLEntry]:
    ctx.require_permission(Permission.DOCUMENT_ACL_MANAGE, action="document:acl:manage")
    with rls_transaction(conn, ctx) as cur:
        cur.execute(
            """
            SELECT document_id::text, document_version, principal_type, principal_id, permission, effect
            FROM document_acls
            WHERE tenant_id = %s AND document_id = %s
            ORDER BY document_version DESC, principal_type, principal_id;
            """,
            (ctx.tenant_id, document_id),
        )
        rows = cur.fetchall()
    return [
        DocumentACLEntry(
            document_id=r[0],
            document_version=int(r[1]),
            principal_type=r[2],
            principal_id=r[3],
            permission=r[4],
            effect=r[5],
        )
        for r in rows
    ]


@router.post("/documents/{document_id}/acl", status_code=status.HTTP_200_OK)
def set_document_acl(
    document_id: str,
    payload: DocumentACLRequest,
    ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    admin_conn = container.open_admin_connection()
    try:
        sec = SecurityRepository(admin_conn)
        with rls_transaction(admin_conn, ctx):
            sec.set_document_acl_authorized(
                ctx,
                tenant_id=ctx.tenant_id,
                document_id=document_id,
                document_version=payload.document_version,
                principal_type=payload.principal_type,
                principal_id=payload.principal_id,
                effect=payload.effect,
                permission=payload.permission,
            )
    finally:
        admin_conn.close()
    return {"status": "updated", "document_id": document_id, "document_version": payload.document_version}


@router.delete("/documents/{document_id}/acl", status_code=status.HTTP_200_OK)
def revoke_document_acl(
    document_id: str,
    document_version: int = 1,
    principal_type: str = "user",
    principal_id: str = "",
    permission: str = "read",
    ctx: SecurityContext = Depends(get_current_context),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    ctx.require_permission(Permission.DOCUMENT_ACL_MANAGE, action="document:acl:manage")
    admin_conn = container.open_admin_connection()
    try:
        sec = SecurityRepository(admin_conn)
        with rls_transaction(admin_conn, ctx):
            deleted = sec.revoke_document_acl(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
                document_version=document_version,
                principal_type=principal_type,
                principal_id=principal_id,
                permission=permission,
                actor=ctx,
            )
    finally:
        admin_conn.close()
    return {"status": "revoked" if deleted else "not_found", "deleted": deleted}
