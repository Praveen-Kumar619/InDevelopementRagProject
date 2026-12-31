export interface TenantSummary {
  tenant_id: string;
  display_name: string;
  roles: string[];
  permissions: string[];
}

export interface AuthSession {
  access_token: string;
  user_id: string;
  email: string;
  active_tenant_id: string;
  roles: string[];
  permissions: string[];
  workspaces: TenantSummary[];
}

export interface CitationOut {
  label: string;
  document_id: string;
  document_version: number;
  document_name: string;
  page_number: number;
  physical_page_number?: number | null;
  source_location?: string | null;
  file_format: string;
  excerpt: string;
}

export interface ProgressStep {
  stage: string;
  duration_ms: number;
}

export interface ChatQueryResponse {
  conversation_id: string;
  message_id: string;
  answer: string;
  status: string;
  verification_status: string;
  abstained: boolean;
  citations: CitationOut[];
  latency_ms: number;
  retrieval_attempts: number;
  selected_mode: string;
  progress_steps: ProgressStep[];
}

export interface ConversationSummary {
  conversation_id: string;
  title: string;
  retrieval_profile: string;
  created_at: string;
  updated_at: string;
}

export interface MessageOut {
  message_id: string;
  role: "user" | "assistant";
  content: string;
  status: string;
  verification_status: string;
  latency_ms: number;
  retrieval_attempts: number;
  suppressed: boolean;
  citations: CitationOut[];
  created_at: string;
}

export interface DocumentSummary {
  document_id: string;
  document_name: string;
  document_version: number;
  file_format: string;
  total_pages: number;
  chunk_count: number;
  extraction_status: string;
  retrieval_profile: string;
  visibility: string;
}

export interface DocumentPageResponse {
  document_id: string;
  document_version: number;
  document_name: string;
  page_number: number;
  physical_page_number?: number | null;
  source_location?: string | null;
  file_format: string;
  text: string;
}

export interface IngestionJobOut {
  job_id: string;
  filename: string;
  file_format: string;
  retrieval_profile: string;
  status: string;
  document_id?: string | null;
  document_version?: number | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || "";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  token?: string | null,
  tenantId?: string | null
): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (tenantId) headers.set("X-Tenant-Id", tenantId);
  if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const resp = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const data = await resp.json();
      detail = data.detail || data.error || detail;
    } catch {
      /* ignore non-JSON error bodies */
    }
    throw new ApiError(resp.status, detail);
  }
  if (resp.status === 204) return undefined as T;
  return (await resp.json()) as T;
}

