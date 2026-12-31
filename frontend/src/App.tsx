import React, { useState } from "react";
import { Navigate, NavLink, Route, Routes } from "react-router-dom";
import {
  Activity,
  BarChart3,
  FileText,
  KeyRound,
  LogOut,
  MessageSquare,
  MessagesSquare,
  Moon,
  Sun,
  Users,
} from "lucide-react";
import { useAuth } from "./auth";
import { LoginPage } from "./pages/LoginPage";
import { ChatPage } from "./pages/ChatPage";
import { DocumentsPage } from "./pages/DocumentsPage";
import {
  AuditPage,
  ConversationsPage,
  EvaluationsPage,
  PermissionsPage,
  UsersPage,
} from "./pages/AdminPages";

const Shell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { session, logout, switchWorkspace, hasPermission } = useAuth();
  const [light, setLight] = useState(false);

  const toggleTheme = () => {
    const next = !light;
    setLight(next);
    document.documentElement.dataset.theme = next ? "light" : "dark";
  };

  if (!session) return <Navigate to="/login" replace />;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-badge">ER</div>
          <span>Enterprise RAG</span>
        </div>
        <div>
          <label style={{ fontSize: 11, color: "var(--muted)" }}>Workspace</label>
          <select
            className="select"
            style={{ marginTop: 4 }}
            value={session.active_tenant_id}
            onChange={(e) => switchWorkspace(e.target.value)}
          >
            {session.workspaces.map((w) => (
              <option key={w.tenant_id} value={w.tenant_id}>
                {w.display_name} ({w.tenant_id})
              </option>
            ))}
          </select>
        </div>
        <nav className="nav-list">
          {hasPermission("query:execute") && (
            <NavLink to="/chat" className="nav-item"><MessageSquare size={16} /> Ask AI</NavLink>
          )}
          <NavLink to="/conversations" className="nav-item"><MessagesSquare size={16} /> Conversations</NavLink>
          {hasPermission("document:read") && (
            <NavLink to="/documents" className="nav-item"><FileText size={16} /> Documents</NavLink>
          )}
          <NavLink to="/evaluations" className="nav-item"><BarChart3 size={16} /> Evaluations</NavLink>
          {hasPermission("tenant:membership:manage") && (
            <NavLink to="/users" className="nav-item"><Users size={16} /> Users</NavLink>
          )}
          {hasPermission("document:acl:manage") && (
            <NavLink to="/permissions" className="nav-item"><KeyRound size={16} /> Permissions</NavLink>
          )}
          {hasPermission("audit:read") && (
            <NavLink to="/audit" className="nav-item"><Activity size={16} /> Audit Logs</NavLink>
          )}
        </nav>
        <div style={{ display: "grid", gap: 8 }}>
          <button className="btn btn-secondary" onClick={toggleTheme} style={{ justifyContent: "center" }}>
            {light ? <Moon size={14} /> : <Sun size={14} />}
            {light ? "Dark" : "Light"} Theme
          </button>
          <button className="btn btn-secondary" onClick={logout} style={{ justifyContent: "center" }}>
            <LogOut size={14} /> Sign Out
          </button>
        </div>
      </aside>
      <div className="main-area">
        <header className="topbar">
          <div style={{ fontSize: 13, color: "var(--muted)" }}>
            Tenant: <strong style={{ color: "var(--text)" }}>{session.active_tenant_id}</strong>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
            <span className="badge">{session.roles.join(", ")}</span>
            <strong>{session.email}</strong>
          </div>
        </header>
        <main className="content">{children}</main>
      </div>
    </div>
  );
};

export default function App() {
  const { session } = useAuth();
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route path="/chat" element={<Shell><ChatPage /></Shell>} />
      <Route path="/conversations" element={<Shell><ConversationsPage /></Shell>} />
      <Route path="/documents" element={<Shell><DocumentsPage /></Shell>} />
      <Route path="/evaluations" element={<Shell><EvaluationsPage /></Shell>} />
      <Route path="/users" element={<Shell><UsersPage /></Shell>} />
      <Route path="/permissions" element={<Shell><PermissionsPage /></Shell>} />
      <Route path="/audit" element={<Shell><AuditPage /></Shell>} />
      <Route path="*" element={<Navigate to={session ? "/chat" : "/login"} replace />} />
    </Routes>
  );
}

