import { createContext, useContext, useState, useEffect, useCallback } from "react";
import type { ReactNode } from "react";
import { authService } from '../services/authService';
import type { AuthUser, AuthTokens, LoginPayload, RegisterPayload } from '../types/auth.types';

interface AuthContextType {
  user: AuthUser | null;
  accessToken: string | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  /** Accepts credentials, calls the API, stores tokens, sets user */
  login: (payload: LoginPayload) => Promise<void>;
  /** Accepts registration fields, calls the API */
  register: (payload: RegisterPayload) => Promise<{ user_id: string; message: string }>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextType | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [accessToken, setAccessToken] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(true);

  // ── Restore session on mount ──────────────────────────────────────────────
  useEffect(() => {
    const storedAccess = localStorage.getItem('fynnances_access');
    const storedUser = localStorage.getItem('fynnances_user');
    const storedRefresh = localStorage.getItem('fynnances_refresh');

    if (storedAccess && storedUser) {
      setAccessToken(storedAccess);
      setUser(JSON.parse(storedUser));
      setIsLoading(false);
      return;
    }

    if (storedRefresh) {
      // Silent token refresh
      authService
        .refreshToken(storedRefresh)
        .then(({ access, refresh }) => {
          localStorage.setItem('fynnances_access', access);
          // New refresh token may be issued (ROTATE_REFRESH_TOKENS=True)
          localStorage.setItem('fynnances_refresh', refresh);
          setAccessToken(access);
          return authService.getMe();
        })
        .then((profile) => {
          // getMe() returns User shape — adapt to AuthUser
          const authUser: AuthUser = {
            user_id: profile.user_id,
            email: profile.email,
            full_name: profile.full_name,
            subscription_plan: profile.subscription_plan,
            is_trial_active: profile.is_trial_active,
            trial_days_remaining: profile.trial_days_remaining,
            country: profile.country,
            currency: profile.currency,
          };
          setUser(authUser);
          localStorage.setItem('fynnances_user', JSON.stringify(authUser));
        })
        .catch(() => {
          localStorage.removeItem('fynnances_access');
          localStorage.removeItem('fynnances_refresh');
          localStorage.removeItem('fynnances_user');
        })
        .finally(() => setIsLoading(false));
      return;
    }

    setIsLoading(false);
  }, []);

  // ── login: takes credentials → calls API → stores everything ─────────────
  const login = useCallback(async (payload: LoginPayload) => {
    const tokens: AuthTokens = await authService.login(payload);

    localStorage.setItem('fynnances_access', tokens.access);
    localStorage.setItem('fynnances_refresh', tokens.refresh);
    localStorage.setItem('fynnances_user', JSON.stringify(tokens.user));

    setAccessToken(tokens.access);
    setUser(tokens.user);
  }, []);

  // ── register: calls API, does NOT auto-login (email verification required)
  const register = useCallback(
    (payload: RegisterPayload) => authService.register(payload),
    [],
  );

  // ── logout ────────────────────────────────────────────────────────────────
  const logout = useCallback(() => {
    localStorage.removeItem('fynnances_access');
    localStorage.removeItem('fynnances_refresh');
    localStorage.removeItem('fynnances_user');
    setAccessToken(null);
    setUser(null);
  }, []);

  return (
    <AuthContext.Provider
      value={{
        user,
        accessToken,
        isAuthenticated: !!user,
        isLoading,
        login,
        register,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextType {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}