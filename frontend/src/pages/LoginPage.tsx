import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { ShieldCheck } from "lucide-react";
import { useAuth } from "../auth";

export const LoginPage: React.FC = () => {
  const { login } = useAuth();
  const nav = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      await login(email.trim(), password);
      nav("/chat");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="login-wrap">
      <div className="card login-card">
        <div className="brand" style={{ marginBottom: 18 }}>
          <div className="brand-badge">ER</div>
          <div>
            <div>Enterprise Agentic RAG</div>
            <div style={{ fontSize: 12, color: "var(--muted)", fontWeight: 400 }}>
              Local-First Secure Knowledge Platform
            </div>
          </div>
        </div>
        <form onSubmit={onSubmit} style={{ display: "grid", gap: 12 }}>
          <div>
            <label style={{ fontSize: 12, color: "var(--muted)" }}>Work Email</label>
            <input
              className="input"
              type="email"
              required
              autoComplete="username"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="name@company.local"
            />
          </div>
          <div>
            <label style={{ fontSize: 12, color: "var(--muted)" }}>Password</label>
            <input
              className="input"
              type="password"
              required
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </div>
          {error && (
            <div className="badge badge-err" style={{ borderRadius: 8, padding: "8px 10px" }}>
              {error}
            </div>
          )}
          <button className="btn" type="submit" disabled={loading} style={{ justifyContent: "center" }}>
            <ShieldCheck size={16} />
            {loading ? "Signing in..." : "Sign In"}
          </button>
        </form>
        <div style={{ marginTop: 16, fontSize: 12, color: "var(--muted)", lineHeight: 1.5 }}>
          Access tokens are held strictly in memory. Microsoft Entra ID SSO is an optional cloud
          configuration and is disabled in local development mode.
        </div>
      </div>
    </div>
  );
};

