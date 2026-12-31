import React, { createContext, useCallback, useContext, useState } from "react";
import { apiRequest, AuthSession, TenantSummary } from "./api";

interface AuthContextValue {
  session: AuthSession | null;
  login: (email: string, password: string, tenantId?: string) => Promise<void>;
  logout: () => void;
  switchWorkspace: (tenantId: string) => Promise<void>;
  hasPermission: (perm: string) => boolean;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  // Keep access token strictly in memory (not persistent localStorage) to reduce XSS exposure.
  const [session, setSession] = useState<AuthSession | null>(null);

  const login = useCallback(async (email: string, password: string, tenantId?: string) => {
    const data = await apiRequest<AuthSession>("/api/v1/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password, tenant_id: tenantId || undefined }),
    });
    setSession(data);
  }, []);

  const logout = useCallback(() => {
    if (session?.access_token) {
      apiRequest("/api/v1/auth/logout", { method: "POST" }, session.access_token).catch(() => undefined);
    }
    setSession(null);
  }, [session]);

  const switchWorkspace = useCallback(
    async (tenantId: string) => {
      if (!session) return;
      const ws: TenantSummary | undefined = session.workspaces.find((w) => w.tenant_id === tenantId);
      if (!ws) return;
      const me = await apiRequest<{
        roles: string[];
        permissions: string[];
        active_tenant_id: string;
        workspaces: TenantSummary[];
      }>("/api/v1/auth/me", {}, session.access_token, tenantId);
      setSession({
        ...session,
        active_tenant_id: me.active_tenant_id,
        roles: me.roles,
        permissions: me.permissions,
        workspaces: me.workspaces,
      });
    },
    [session]
  );

  const hasPermission = useCallback(
    (perm: string) => Boolean(session?.permissions.includes(perm)),
    [session]
  );

  return (
    <AuthContext.Provider value={{ session, login, logout, switchWorkspace, hasPermission }}>
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}

