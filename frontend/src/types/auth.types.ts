export interface RegisterPayload {
  password2: any;
  email: string;
  password: string;
  confirm_password: string;
  first_name: string;
  last_name: string;
  username: string;
  country: 'US' | 'GB' | 'CA' | 'AU';
}

export interface LoginPayload {
  email: string;
  password: string;
}

export interface AuthUser {
  user_id: string;
  email: string;
  first_name: string;
  last_name: string;
  full_name: string;
  is_email_verified: boolean;
  subscription_plan: string;
  is_trial_active: boolean;
  trial_days_remaining: number;
  country: string;
  currency: string;
}

export interface AuthTokens {
  access: string;
  refresh: string;
  user: AuthUser;
}

export interface User {
  user_id: string;
  email: string;
  username: string;
  first_name: string;
  last_name: string;
  full_name: string;
  country: string;
  currency: string;
  profile_picture?: string;
  auth_provider: string;
  is_email_verified: boolean;
  subscription_plan: string;
  is_trial_active: boolean;
  trial_days_remaining: number;
  trial_start?: string;
  trial_end?: string;
  stripe_customer_id?: string;
  created_at: string;
  updated_at: string;
}

export interface AuthState {
  user: AuthUser | null;
  tokens: AuthTokens | null;
  isAuthenticated: boolean;
  isLoading: boolean;
}

export interface ApiError {
  detail?: string;
  email?: string[];
  password?: string[];
  username?: string[];
  non_field_errors?: string[];
  [key: string]: string[] | string | undefined;
}