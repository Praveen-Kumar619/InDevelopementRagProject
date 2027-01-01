import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Trash2 } from "lucide-react";
import { apiRequest, ConversationSummary } from "../api";
import { useAuth } from "../auth";

export const ConversationsPage: React.FC = () => {
  const { session } = useAuth();
  const nav = useNavigate();
  const [items, setItems] = useState<ConversationSummary[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    if (!session) return;
    try {
      const list = await apiRequest<ConversationSummary[]>("/api/v1/conversations", {}, session.access_token, session.active_tenant_id);
      setItems(list);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load conversations.");
    }
  };
  useEffect(() => { load(); }, [session]);

  return (
    <div className="card">
      <strong style={{ display: "block", marginBottom: 12 }}>Saved Conversations</strong>
      {error && <div className="badge badge-err">{error}</div>}
      <table className="table">
        <thead><tr><th>Title</th><th>Profile</th><th>Updated</th><th></th></tr></thead>
        <tbody>
          {items.length === 0 && <tr><td colSpan={4} style={{ color: "var(--muted)" }}>No conversations yet.</td></tr>}
          {items.map((c) => (
            <tr key={c.conversation_id}>
              <td style={{ cursor: "pointer", color: "var(--accent)" }} onClick={() => nav(`/chat?c=${c.conversation_id}`)}>{c.title}</td>
              <td>{c.retrieval_profile}</td>
              <td style={{ color: "var(--muted)" }}>{new Date(c.updated_at).toLocaleString()}</td>
              <td>
                <button
                  className="btn btn-secondary"
                  style={{ padding: "4px 8px" }}
                  onClick={async () => {
                    if (!session) return;
                    await apiRequest(`/api/v1/conversations/${c.conversation_id}`, { method: "DELETE" }, session.access_token, session.active_tenant_id);
                    load();
                  }}
                >
                  <Trash2 size={13} />
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

export const EvaluationsPage: React.FC = () => {
  const { session } = useAuth();
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!session) return;
    apiRequest("/api/v1/evaluations/summary", {}, session.access_token, session.active_tenant_id)
      .then(setData)
      .catch((err) => setError(err.message));
  }, [session]);

  if (error) return <div className="badge badge-err">{error}</div>;
  if (!data) return <div className="card">Loading real benchmark artifacts...</div>;

  const tier1 = data.phase5_historical?.tier1_retrieval || {};
  const ragas = data.phase5_1_smoke?.metrics || {};
  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
          <strong>Evaluation & Regression Status</strong>
          <span className={`badge ${data.approved_modern_baseline_present ? "badge-ok" : "badge-warn"}`}>
            {data.regression_gate_message || data.regression_gate_status}
          </span>
        </div>
        <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 6 }}>{data.historical_label}</div>
      </div>

      <div className="card">
        <strong style={{ display: "block", marginBottom: 10 }}>Phase 5 Historical Retrieval Comparison</strong>
        <table className="table">
          <thead><tr><th>Mode</th><th>Recall@5</th><th>MRR@5</th><th>Mean Latency</th></tr></thead>
          <tbody>
            {Object.entries(tier1).map(([mode, stats]: [string, any]) => (
              <tr key={mode}>
                <td>{mode}</td>
                <td>{typeof stats.recall_at_5 === "number" ? stats.recall_at_5.toFixed(4) : "—"}</td>
                <td>
                  <div>{typeof stats.mrr_at_5 === "number" ? stats.mrr_at_5.toFixed(4) : "—"}</div>
                  {typeof stats.mrr_at_5 === "number" && (
                    <div className="bar-track" style={{ marginTop: 4 }}><div className="bar-fill" style={{ width: `${stats.mrr_at_5 * 100}%` }} /></div>
                  )}
                </td>
                <td>{typeof stats.mean_latency_ms === "number" ? `${stats.mean_latency_ms.toFixed(2)} ms` : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {Object.keys(ragas).length > 0 && (
        <div className="card">
          <strong style={{ display: "block", marginBottom: 6 }}>
            Phase 5.1 Smoke RAGAS Metrics (dataset: {data.phase5_1_smoke?.dataset_version})
          </strong>
          <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 10 }}>
            Small-sample smoke run ({(data.phase5_1_smoke?.subset_ids || []).join(", ")}). Not a production-scale guarantee.
          </div>
          <table className="table">
            <thead><tr><th>Metric</th><th>Mean</th><th>Evaluated / Applicable</th><th>Total</th><th>Failures</th><th>Coverage</th></tr></thead>
            <tbody>
              {Object.entries(ragas).map(([name, m]: [string, any]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{typeof m.mean === "number" ? m.mean.toFixed(4) : "—"}</td>
                  <td>{m.evaluated_count ?? "—"} / {m.applicable_count ?? "—"}</td>
                  <td>{m.total_samples ?? "—"}</td>
                  <td>{m.execution_failure_count ?? 0}</td>
                  <td>{typeof m.coverage_rate === "number" ? `${(m.coverage_rate * 100).toFixed(0)}%` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {data.phase8_1_benchmark?.available && (
        <div className="card">
          <strong style={{ display: "block", marginBottom: 6 }}>
            Phase 8.1 Corrected Retrieval Ablation ({data.phase8_1_benchmark.num_docs} synthetic docs, component-level)
          </strong>
          <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 10 }}>
            Isolated PostgreSQL schema benchmark ({data.phase8_1_benchmark.num_queries} queries). Not an authenticated API capacity guarantee.
          </div>
          <table className="table">
            <thead><tr><th>Mode</th><th>P@3</th><th>R@5</th><th>MRR@10</th><th>nDCG@5</th><th>Mean Latency</th><th>p95 Latency</th></tr></thead>
            <tbody>
              {Object.entries(data.phase8_1_benchmark.retrieval_ablation || {}).map(([mode, s]: [string, any]) => (
                <tr key={mode}>
                  <td>{mode}</td>
                  <td>{typeof s.precision_at_3 === "number" ? s.precision_at_3.toFixed(4) : "—"}</td>
                  <td>{typeof s.recall_at_5 === "number" ? s.recall_at_5.toFixed(4) : "—"}</td>
                  <td>{typeof s.mrr_at_10 === "number" ? s.mrr_at_10.toFixed(4) : "—"}</td>
                  <td>{typeof s.ndcg_at_5 === "number" ? s.ndcg_at_5.toFixed(4) : "—"}</td>
                  <td>{typeof s.mean_latency_ms === "number" ? `${s.mean_latency_ms.toFixed(2)} ms` : "—"}</td>
                  <td>{typeof s.p95_latency_ms === "number" ? `${s.p95_latency_ms.toFixed(2)} ms` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};

export const UsersPage: React.FC = () => {
  const { session } = useAuth();
  const [users, setUsers] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!session) return;
    apiRequest<any[]>("/api/v1/users", {}, session.access_token, session.active_tenant_id)
      .then(setUsers)
      .catch((err) => setError(err.message));
  }, [session]);
  return (
    <div className="card">
      <strong style={{ display: "block", marginBottom: 12 }}>Tenant Users & Roles</strong>
      {error && <div className="badge badge-err">{error}</div>}
      <table className="table">
        <thead><tr><th>User ID</th><th>Email</th><th>Roles</th><th>Groups</th><th>Active</th></tr></thead>
        <tbody>
          {users.map((u) => (
            <tr key={u.user_id}>
              <td>{u.user_id}</td>
              <td>{u.email}</td>
              <td>{u.roles.join(", ")}</td>
              <td>{u.groups.join(", ") || "—"}</td>
              <td><span className={`badge ${u.is_active && u.membership_active ? "badge-ok" : "badge-err"}`}>{u.is_active && u.membership_active ? "active" : "disabled"}</span></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

export const PermissionsPage: React.FC = () => {
  const { session } = useAuth();
  const [docId, setDocId] = useState("");
  const [docVer, setDocVer] = useState(1);
  const [principalType, setPrincipalType] = useState<"user" | "group" | "tenant_wide">("user");
  const [principalId, setPrincipalId] = useState("");
  const [acls, setAcls] = useState<any[]>([]);
  const [msg, setMsg] = useState<string | null>(null);

  const load = async () => {
    if (!session || !docId.trim()) return;
    try {
      const list = await apiRequest<any[]>(`/api/v1/documents/${docId.trim()}/acl`, {}, session.access_token, session.active_tenant_id);
      setAcls(list);
      setMsg(null);
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "Failed to load ACLs.");
    }
  };

  const grant = async () => {
    if (!session || !docId.trim()) return;
    try {
      await apiRequest(`/api/v1/documents/${docId.trim()}/acl`, {
        method: "POST",
        body: JSON.stringify({
          document_version: docVer,
          principal_type: principalType,
          principal_id: principalType === "tenant_wide" ? "*" : principalId.trim(),
          effect: "allow",
          permission: "read",
        }),
      }, session.access_token, session.active_tenant_id);
      load();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "ACL update failed.");
    }
  };

  return (
    <div className="card" style={{ display: "grid", gap: 12 }}>
      <strong>Document Version ACL Management</strong>
      <div className="grid-4">
        <input className="input" placeholder="Document UUID" value={docId} onChange={(e) => setDocId(e.target.value)} />
        <input className="input" type="number" min={1} value={docVer} onChange={(e) => setDocVer(Number(e.target.value))} />
        <select className="select" value={principalType} onChange={(e) => setPrincipalType(e.target.value as any)}>
          <option value="user">user</option>
          <option value="group">group</option>
          <option value="tenant_wide">tenant_wide</option>
        </select>
        <input className="input" placeholder="Principal ID (user/group)" value={principalId} onChange={(e) => setPrincipalId(e.target.value)} disabled={principalType === "tenant_wide"} />
      </div>
      <div style={{ display: "flex", gap: 8 }}>
        <button className="btn btn-secondary" onClick={load}>Load ACLs</button>
        <button className="btn" onClick={grant}>Grant Read ACL</button>
      </div>
      {msg && <div className="badge badge-warn">{msg}</div>}
      {acls.length > 0 && (
        <table className="table">
          <thead><tr><th>Version</th><th>Principal</th><th>Permission</th><th>Effect</th></tr></thead>
          <tbody>
            {acls.map((a, i) => (
              <tr key={i}>
                <td>v{a.document_version}</td>
                <td>{a.principal_type}:{a.principal_id}</td>
                <td>{a.permission}</td>
                <td><span className={`badge ${a.effect === "allow" ? "badge-ok" : "badge-err"}`}>{a.effect}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
};

export const AuditPage: React.FC = () => {
  const { session } = useAuth();
  const [events, setEvents] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!session) return;
    apiRequest<any[]>("/api/v1/audit/events?limit=100", {}, session.access_token, session.active_tenant_id)
      .then(setEvents)
      .catch((err) => setError(err.message));
  }, [session]);
  return (
    <div className="card">
      <strong style={{ display: "block", marginBottom: 12 }}>Security Audit Logs</strong>
      {error && <div className="badge badge-err">{error}</div>}
      <table className="table">
        <thead><tr><th>Time</th><th>Actor</th><th>Event</th><th>Outcome</th><th>Resource</th><th>Reason</th></tr></thead>
        <tbody>
          {events.map((e) => (
            <tr key={e.event_id}>
              <td style={{ color: "var(--muted)" }}>{new Date(e.created_at).toLocaleString()}</td>
              <td>{e.actor_user_id || "—"}</td>
              <td>{e.event_type}</td>
              <td><span className={`badge ${e.outcome === "success" ? "badge-ok" : "badge-err"}`}>{e.outcome}</span></td>
              <td>{e.target_resource_id || "—"}</td>
              <td>{e.reason_code}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

