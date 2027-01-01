import React, { useCallback, useEffect, useState } from "react";
import { Trash2, Upload } from "lucide-react";
import { apiRequest, DocumentSummary, IngestionJobOut } from "../api";
import { useAuth } from "../auth";

export const DocumentsPage: React.FC = () => {
  const { session, hasPermission } = useAuth();
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [search, setSearch] = useState("");
  const [jobs, setJobs] = useState<IngestionJobOut[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);

  const loadDocs = useCallback(async () => {
    if (!session) return;
    try {
      const q = search.trim() ? `?search=${encodeURIComponent(search.trim())}` : "";
      const list = await apiRequest<DocumentSummary[]>(
        `/api/v1/documents${q}`,
        {},
        session.access_token,
        session.active_tenant_id
      );
      setDocs(list);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load documents.");
    }
  }, [session, search]);

  useEffect(() => {
    loadDocs();
  }, [loadDocs]);

  // Clear job/doc state on workspace switch to prevent cross-tenant UI bleed.
  useEffect(() => {
    setJobs([]);
    setDocs([]);
    setError(null);
  }, [session?.active_tenant_id]);

  // Bounded continuous polling until every active ingestion job reaches a terminal state.
  useEffect(() => {
    if (!session) return;
    const active = jobs.filter((j) => j.status === "queued" || j.status === "processing");
    if (active.length === 0) return;
    let cancelled = false;
    const timer = window.setInterval(async () => {
      let anyDone = false;
      const updates = await Promise.all(
        active.map(async (j) => {
          try {
            const u = await apiRequest<IngestionJobOut>(
              `/api/v1/ingestion/jobs/${j.job_id}`,
              {},
              session.access_token,
              session.active_tenant_id
            );
            if (u.status === "completed") anyDone = true;
            return u;
          } catch {
            return j;
          }
        })
      );
      if (cancelled) return;
      const byId = new Map(updates.map((u) => [u.job_id, u]));
      setJobs((prev) => prev.map((j) => byId.get(j.job_id) || j));
      if (anyDone) loadDocs();
    }, 1500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [jobs, session, loadDocs]);

  const onUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!session || !e.target.files?.length) return;
    const file = e.target.files[0];
    setUploading(true);
    setError(null);
    const fd = new FormData();
    fd.append("file", file);
    fd.append("grant_owner_read", "true");
    try {
      const job = await apiRequest<IngestionJobOut>(
        "/api/v1/documents/upload",
        { method: "POST", body: fd },
        session.access_token,
        session.active_tenant_id
      );
      setJobs((prev) => [job, ...prev]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const onDelete = async (docId: string, name: string) => {
    if (!session || !confirm(`Delete all authorized versions of '${name}'?`)) return;
    try {
      await apiRequest(`/api/v1/documents/${docId}`, { method: "DELETE" }, session.access_token, session.active_tenant_id);
      loadDocs();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed.");
    }
  };

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
        <input
          className="input"
          style={{ maxWidth: 320 }}
          placeholder="Search authorized documents..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        {hasPermission("document:ingest") && (
          <label className="btn" style={{ cursor: uploading ? "wait" : "pointer" }}>
            <Upload size={15} />
            {uploading ? "Uploading..." : "Upload PDF / DOCX / TXT"}
            <input type="file" accept=".pdf,.docx,.txt" hidden onChange={onUpload} disabled={uploading} />
          </label>
        )}
      </div>

      {error && <div className="badge badge-err" style={{ padding: "8px 10px", borderRadius: 8 }}>{error}</div>}

      {jobs.length > 0 && (
        <div className="card">
          <strong style={{ fontSize: 13 }}>Recent Ingestion Jobs</strong>
          <table className="table" style={{ marginTop: 8 }}>
            <thead>
              <tr><th>File</th><th>Format</th><th>Status</th><th>Detail</th></tr>
            </thead>
            <tbody>
              {jobs.map((j) => (
                <tr key={j.job_id}>
                  <td>{j.filename}</td>
                  <td>{j.file_format}</td>
                  <td><span className={`badge ${j.status === "completed" ? "badge-ok" : j.status === "failed" ? "badge-err" : "badge-warn"}`}>{j.status}</span></td>
                  <td style={{ color: "var(--muted)" }}>{j.error_message || (j.document_version ? `v${j.document_version}` : "")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="card">
        <table className="table">
          <thead>
            <tr><th>Name</th><th>Type</th><th>Version</th><th>Pages</th><th>Chunks</th><th>Status</th><th></th></tr>
          </thead>
          <tbody>
            {docs.length === 0 && (
              <tr><td colSpan={7} style={{ color: "var(--muted)" }}>No authorized documents found.</td></tr>
            )}
            {docs.map((d) => (
              <tr key={`${d.document_id}:${d.document_version}`}>
                <td>{d.document_name}</td>
                <td><span className="badge">{d.file_format}</span></td>
                <td>v{d.document_version}</td>
                <td>{d.total_pages}</td>
                <td>{d.chunk_count}</td>
                <td><span className="badge badge-ok">{d.extraction_status}</span></td>
                <td>
                  {hasPermission("document:delete") && (
                    <button className="btn btn-danger" style={{ padding: "4px 8px" }} onClick={() => onDelete(d.document_id, d.document_name)}>
                      <Trash2 size={13} />
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

