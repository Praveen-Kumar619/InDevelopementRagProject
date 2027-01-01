"""Public Pydantic request/response schemas (never serialize raw graph state or secrets)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    error: str
    detail: str
    correlation_id: str | None = None


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=256)
    tenant_id: str | None = Field(default=None, max_length=128)


class TenantSummary(BaseModel):
    tenant_id: str
    display_name: str
    roles: list[str]
    permissions: list[str]


class LoginResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user_id: str
    email: str
    active_tenant_id: str
    roles: list[str]
    permissions: list[str]
    workspaces: list[TenantSummary]


class UserMeResponse(BaseModel):
    user_id: str
    email: str
    active_tenant_id: str
    roles: list[str]
    permissions: list[str]
    group_ids: list[str]
    auth_provider: str
    workspaces: list[TenantSummary]


class CitationOut(BaseModel):
    label: str
    document_id: str
    document_version: int
    document_name: str
    page_number: int
    physical_page_number: int | None = None
    source_location: str | None = None
    file_format: str = "pdf"
    excerpt: str = ""


class ChatQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    conversation_id: str | None = None
    retrieval_profile: str | None = None


class ProgressStep(BaseModel):
    stage: str
    duration_ms: float


class ChatQueryResponse(BaseModel):
    conversation_id: str
    message_id: str
    answer: str
    status: str
    verification_status: str
    abstained: bool
    citations: list[CitationOut]
    latency_ms: float
    retrieval_attempts: int
    selected_mode: str
    execution_profile: str = "fast_local"
    progress_steps: list[ProgressStep] = Field(default_factory=list)


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    retrieval_profile: str
    created_at: str
    updated_at: str


class CreateConversationRequest(BaseModel):
    title: str = Field(default="New Conversation", min_length=1, max_length=200)
    retrieval_profile: str | None = None


class MessageOut(BaseModel):
    message_id: str
    role: Literal["user", "assistant"]
    content: str
    status: str
    verification_status: str
    latency_ms: float
    retrieval_attempts: int
    suppressed: bool = False
    citations: list[CitationOut] = Field(default_factory=list)
    created_at: str


class ConversationDetailResponse(BaseModel):
    conversation_id: str
    title: str
    retrieval_profile: str
    messages: list[MessageOut]
    created_at: str
    updated_at: str


class DocumentSummary(BaseModel):
    document_id: str
    document_name: str
    document_version: int
    file_format: str
    total_pages: int
    chunk_count: int
    extraction_status: str
    retrieval_profile: str
    visibility: str


class DocumentPageResponse(BaseModel):
    document_id: str
    document_version: int
    document_name: str
    page_number: int
    physical_page_number: int | None = None
    source_location: str | None = None
    file_format: str
    text: str


class IngestionJobOut(BaseModel):
    job_id: str
    filename: str
    file_format: str
    retrieval_profile: str
    status: str
    document_id: str | None = None
    document_version: int | None = None
    error_message: str | None = None
    created_at: str
    updated_at: str


class CreateUserRequest(BaseModel):
    user_id: str = Field(..., min_length=2, max_length=128)
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=8, max_length=256)
    role_name: str = Field(default="knowledge_reader")


class AssignRoleRequest(BaseModel):
    role_name: str


class CreateGroupRequest(BaseModel):
    group_id: str = Field(..., min_length=2, max_length=128)
    display_name: str = Field(..., min_length=2, max_length=200)


class GroupMemberRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)


class DocumentACLRequest(BaseModel):
    document_version: int = Field(default=1, ge=1)
    principal_type: Literal["user", "group", "tenant_wide"]
    principal_id: str = Field(default="*", max_length=128)
    effect: Literal["allow", "deny"] = "allow"
    permission: Literal["read", "write", "admin"] = "read"


class DocumentACLEntry(BaseModel):
    document_id: str
    document_version: int
    principal_type: str
    principal_id: str
    permission: str
    effect: str


class AuditEventOut(BaseModel):
    event_id: str
    event_type: str
    outcome: str
    reason_code: str
    actor_user_id: str | None = None
    tenant_id: str | None = None
    target_resource_type: str | None = None
    target_resource_id: str | None = None
    correlation_id: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: str

