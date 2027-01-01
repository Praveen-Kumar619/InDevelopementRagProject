import React, { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { FileText, Send, ShieldAlert } from "lucide-react";
import {
  apiRequest,
  ChatQueryResponse,
  CitationOut,
  DocumentPageResponse,
  MessageOut,
  ProgressStep,
} from "../api";
import { useAuth } from "../auth";

export const ChatPage: React.FC = () => {
  const { session } = useAuth();
  const [params] = useSearchParams();
  const [conversationId, setConversationId] = useState<string | null>(params.get("c"));
  const [messages, setMessages] = useState<MessageOut[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [steps, setSteps] = useState<ProgressStep[]>([]);
  const [selectedSource, setSelectedSource] = useState<DocumentPageResponse | null>(null);
  const [sourceError, setSourceError] = useState<string | null>(null);

  // Reset state whenever workspace changes so tenant data never leaks across switches.
  useEffect(() => {
    setConversationId(params.get("c"));
    setMessages([]);
    setSelectedSource(null);
    setSourceError(null);
    setSteps([]);
  }, [session?.active_tenant_id, params]);

  useEffect(() => {
    if (!session || !conversationId) return;
    const ctrl = new AbortController();
    apiRequest<{ messages: MessageOut[] }>(
      `/api/v1/conversations/${conversationId}`,
      { signal: ctrl.signal },
      session.access_token,
      session.active_tenant_id
    )
      .then((d) => setMessages(d.messages))
      .catch((err) => {
        if (err?.name !== "AbortError") setError(err.message);
      });
    return () => ctrl.abort();
  }, [session, conversationId]);

  const openCitation = async (c: CitationOut) => {
    if (!session) return;
    setSourceError(null);
    try {
      const page = await apiRequest<DocumentPageResponse>(
        `/api/v1/documents/${c.document_id}/versions/${c.document_version}/pages/${c.page_number}`,
        {},
        session.access_token,
        session.active_tenant_id
      );
      setSelectedSource(page);
    } catch (err) {
      setSelectedSource(null);
      setSourceError(err instanceof Error ? err.message : "Source access denied.");
    }
  };

  const send = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!session || !input.trim() || loading) return;
    const q = input.trim();
    setInput("");
    setError(null);
    setLoading(true);
    setMessages((prev) => [
      ...prev,
      {
        message_id: `tmp-${Date.now()}`,
        role: "user",
        content: q,
        status: "sending",
        verification_status: "n/a",
        latency_ms: 0,
        retrieval_attempts: 0,
        suppressed: false,
        citations: [],
        created_at: new Date().toISOString(),
      },
    ]);
    try {
      const res = await apiRequest<ChatQueryResponse>(
        "/api/v1/chat/query",
        {
          method: "POST",
          body: JSON.stringify({ query: q, conversation_id: conversationId || undefined }),
        },
        session.access_token,
        session.active_tenant_id
      );
      setConversationId(res.conversation_id);
      setSteps(res.progress_steps || []);
      setMessages((prev) => [
        ...prev,
        {
          message_id: res.message_id,
          role: "assistant",
          content: res.answer,
          status: res.status,
          verification_status: res.verification_status,
          latency_ms: res.latency_ms,
          retrieval_attempts: res.retrieval_attempts,
          suppressed: false,
          citations: res.citations,
          created_at: new Date().toISOString(),
        },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Chat request failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="chat-layout">
      <div className="card" style={{ display: "flex", flexDirection: "column", minHeight: 0 }}>
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
          <strong>Ask AI (Secure LangGraph)</strong>
          <button
            className="btn btn-secondary"
            style={{ padding: "5px 10px", fontSize: 12 }}
            onClick={() => {
              setConversationId(null);
              setMessages([]);
              setSteps([]);
              setSelectedSource(null);
            }}
          >
            New Conversation
          </button>
        </div>
        <div className="chat-messages">
          {messages.length === 0 && (
            <div style={{ color: "var(--muted)", fontSize: 14, padding: 16 }}>
              Ask a question across your authorized documents in{" "}
              <strong>{session?.active_tenant_id}</strong>. All retrieval, reranking, and grounding
              respect document-version ACLs and PostgreSQL RLS.
            </div>
          )}
          {messages.map((m) => (
            <div
              key={m.message_id}
              className={`msg ${m.role === "user" ? "msg-user" : "msg-assistant"}`}
            >
              {m.suppressed && (
                <div className="badge badge-warn" style={{ marginBottom: 6 }}>
                  <ShieldAlert size={12} style={{ marginRight: 4 }} /> Access Revoked
                </div>
              )}
              <div>{m.content}</div>
              {m.role === "assistant" && (
                <div style={{ marginTop: 8, display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center" }}>
                  <span
                    className={`badge ${
                      m.status === "answered"
                        ? "badge-ok"
                        : m.status === "insufficient_evidence"
                          ? "badge-warn"
                          : "badge-err"
                    }`}
                  >
                    {m.status}
                  </span>
                  <span className="badge">{m.verification_status}</span>
                  {m.latency_ms > 0 && (
                    <span className="badge">{(m.latency_ms / 1000).toFixed(2)}s</span>
                  )}
                  {m.retrieval_attempts > 0 && (
                    <span className="badge">{m.retrieval_attempts} retrieval</span>
                  )}
                </div>
              )}
              {m.citations.length > 0 && (
                <div style={{ marginTop: 6 }}>
                  {m.citations.map((c) => (
                    <button
                      key={`${m.message_id}-${c.label}`}
                      className="cite-chip"
                      onClick={() => openCitation(c)}
                    >
                      <FileText size={12} />[{c.label}] {c.document_name} v{c.document_version} p.
                      {c.physical_page_number || c.page_number}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))}
          {loading && (
            <div className="msg msg-assistant" style={{ color: "var(--muted)" }}>
              Running secure LangGraph workflow (local CPU inference may take 15–40s)...
            </div>
          )}
        </div>
        {error && (
          <div className="badge badge-err" style={{ margin: "8px 0", padding: "7px 10px", borderRadius: 8 }}>
            {error}
          </div>
        )}
        <form onSubmit={send} style={{ display: "flex", gap: 8, marginTop: 12 }}>
          <input
            className="input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question about authorized documents..."
            disabled={loading}
          />
          <button className="btn" type="submit" disabled={loading || !input.trim()}>
            <Send size={15} /> Send
          </button>
        </form>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 14, overflowY: "auto" }}>
        <div className="card">
          <div style={{ fontWeight: 600, marginBottom: 8, fontSize: 13 }}>Source Viewer</div>
          {sourceError && <div className="badge badge-err">{sourceError}</div>}
          {!selectedSource && !sourceError && (
            <div style={{ color: "var(--muted)", fontSize: 13 }}>
              Click any inline citation chip to view the authorized extracted page.
            </div>
          )}
          {selectedSource && (
            <div style={{ fontSize: 13, lineHeight: 1.5 }}>
              <div style={{ fontWeight: 600 }}>
                {selectedSource.document_name} (v{selectedSource.document_version})
              </div>
              <div style={{ color: "var(--muted)", fontSize: 12, marginBottom: 8 }}>
                {selectedSource.source_location || `Page ${selectedSource.physical_page_number || selectedSource.page_number}`}
              </div>
              <div
                style={{
                  background: "var(--bg)",
                  border: "1px solid var(--border)",
                  borderRadius: 8,
                  padding: 10,
                  whiteSpace: "pre-wrap",
                  maxHeight: 280,
                  overflowY: "auto",
                }}
              >
                {selectedSource.text}
              </div>
            </div>
          )}
        </div>

        {steps.length > 0 && (
          <div className="card">
            <div style={{ fontWeight: 600, marginBottom: 8, fontSize: 13 }}>
              Completed Processing Steps
            </div>
            <div style={{ display: "grid", gap: 6, fontSize: 12 }}>
              {steps.map((s, i) => (
                <div key={i} style={{ display: "flex", justifyContent: "space-between", color: "var(--muted)" }}>
                  <span>{s.stage}</span>
                  <span>{s.duration_ms.toFixed(0)} ms</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

