import type {
  RegisterPayload,
  LoginPayload,
  AuthTokens,
  User,
  ApiError,
} from '../types/auth.types';

const BASE_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000/api';

async function request<T>(
  path: string,
  options: RequestInit = {},
  withAuth = false,
): Promise<T> {
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(options.headers as Record<string, string>),
  };

  if (withAuth) {
    const access = localStorage.getItem('fynnances_access');
    if (access) headers['Authorization'] = `Bearer ${access}`;
  }

  const res = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers,
    credentials: 'include',
  });

  if (!res.ok) {
    const err: ApiError = await res.json().catch(() => ({
      detail: 'Something went wrong. Please try again.',
    }));
    throw err;
  }

  if (res.status === 204) return {} as T;
  return res.json();
}

export const authService = {
  register: (payload: RegisterPayload) =>
    request<{ user_id: string; message: string }>('/users/auth/register/', {
      method: 'POST',
      body: JSON.stringify({
        email: payload.email,
        password: payload.password,
        confirm_password: payload.password2,
        first_name: payload.first_name,
        last_name: payload.last_name,
        country: payload.country ?? 'US',
        username: payload.username ?? payload.email.split('@')[0],
      }),
    }),

  login: (payload: LoginPayload) =>
    request<AuthTokens>('/users/auth/login/', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  refreshToken: (refresh: string) =>
    request<{ access: string; refresh: string }>('/users/auth/token/refresh/', {
      method: 'POST',
      body: JSON.stringify({ refresh }),
    }),

  getMe: () => request<User>('/users/me/', {}, true),

  verifyEmail: (uid: string, token: string) =>
    request<{ message: string }>(`/users/auth/verify/${uid}/${token}/`),

  forgotPassword: (email: string) =>
    request<{ message: string }>('/users/auth/password-reset/', {
      method: 'POST',
      body: JSON.stringify({ email }),
    }),

  resetPassword: (uid: string, token: string, new_password: string) =>
    request<{ message: string }>('/users/auth/password-reset-confirm/', {
      method: 'POST',
      body: JSON.stringify({ uid, token, new_password }),
    }),

  googleLogin: (access_token: string) =>
    request<AuthTokens>('/users/social/google/', {
      method: 'POST',
      body: JSON.stringify({ access_token }),
    }),

  linkedinLogin: (access_token: string) =>
    request<AuthTokens>('/users/social/linkedin/', {
      method: 'POST',
      body: JSON.stringify({ access_token }),
    }),
};