/**
 * planService.ts  —  Fynnances: My Financial Plan
 *
 * Fixes applied:
 *  1. Import path corrected: '../types/auth.types' (was '../../types/auth.types')
 *  2. Exported as `planService` object so PlanSummary.tsx calls like
 *     planService.getSummary() and planService.recomputeProjection() work.
 *  3. Named exports kept for apiService.ts compatibility.
 */

import type { ApiError } from '../types/auth.types';

const BASE_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000/api';

async function request<T>(
  path: string,
  options: RequestInit = {},
  withAuth = true,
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

// ─── Types ───────────────────────────────────────────────────────────────────

export interface UserProfile {
  id: number;
  birth_year: number;
  birth_month: number;
  gender: string;
  marital_status: string;
  planned_retirement_age: number;
  planned_retirement_year: number | null;
  longevity_age: number;
  partner_birth_year: number | null;
  plan_name: string;
  current_age: number;
  years_to_retirement: number;
  years_in_retirement: number;
  state_of_residence: string;
  country: string;
}

export interface RateAssumptions {
  id?: number;
  portfolio_return_rate: number;
  inflation_rate: number;
  real_return_rate: number;
  bond_return_rate: number;
  equity_return_rate: number;
  property_appreciation_rate: number;
  salary_growth_rate: number;
  effective_income_tax_rate: number;
  capital_gains_tax_rate: number;
  social_security_cola: number;
  is_complete: boolean;
}

export interface SectionCompletion {
  id: number;
  section_id: string;
  label: string;
  total_items: number;
  completed_items: number;
  is_complete: boolean;
  completion_pct: number;
}

export interface ProjectionDataPoint {
  year: number;
  age: number;
  total_assets: number;
  total_liabilities: number;
  net_worth: number;
  investment_assets: number;
  real_estate_value: number;
  total_income: number;
  total_expenses: number;
  annual_surplus: number;
  is_retirement_year: boolean;
}

export interface NetWorthProjection {
  projected_retirement_net_worth: number | null;
  projected_peak_net_worth: number | null;
  projected_peak_year: number | null;
  retirement_success_probability: number | null;
  portfolio_depleted: boolean;
  depletion_age: number | null;
  computed_at: string;
}

export interface LifeEvent {
  id: number;
  event_type: string;
  label: string;
  event_year: number;
  event_age: number | null;
  one_time_amount: number;
  monthly_impact: number;
  notes: string;
}

export interface AssetAccount {
  id: number;
  name: string;
  account_type: string;
  owner: string;
  current_balance: number;
  monthly_contribution: number;
  employer_match_pct: number;
  custom_return_rate: number | null;
  withdrawal_start_age: number | null;
  monthly_withdrawal: number | null;
  institution: string;
  notes: string;
}

export interface Debt {
  id: number;
  name: string;
  debt_type: string;
  original_balance: number;
  current_balance: number;
  annual_interest_rate: number;
  minimum_monthly_payment: number;
  remaining_months: number | null;
  monthly_interest: number;
  payoff_year: number | null;
}

export interface Property {
  id: number;
  name: string;
  property_type: string;
  purchase_price: number;
  purchase_year: number;
  current_value: number;
  custom_appreciation_rate: number | null;
  monthly_rental_income: number;
  monthly_rental_expenses: number;
  planned_sale_year: number | null;
}

export interface IncomeStream {
  id: number;
  name: string;
  income_type: string;
  owner: string;
  amount: number;
  frequency: string;
  start_age: number | null;
  end_age: number | null;
  annual_amount: number;
}

export interface ExpenseItem {
  id: number;
  name: string;
  expense_type: string;
  amount: number;
  frequency: string;
  is_retirement_expense: boolean;
  annual_amount: number;
}

export interface EstatePlan {
  id: number;
  has_will: boolean;
  has_trust: boolean;
  has_power_of_attorney: boolean;
  has_healthcare_directive: boolean;
  target_bequest_amount: number | null;
  charitable_giving_pct: number;
  notes: string;
  completion_pct: number;
}

export interface PlanSummary {
  profile: UserProfile | null;
  rates: RateAssumptions | null;
  section_completions: SectionCompletion[];
  projection: NetWorthProjection | null;
  projection_data: ProjectionDataPoint[];
  life_events: LifeEvent[];
  total_assets: number;
  total_liabilities: number;
  net_worth: number;
  monthly_income: number;
  monthly_expenses: number;
  monthly_surplus: number;
  plan_completion_pct: number;
  total_sections: number;
  completed_sections: number;
}

// ─── planService object ───────────────────────────────────────────────────────
// PlanSummary.tsx calls planService.getSummary() and planService.recomputeProjection()

export const planService = {
  getSummary: (): Promise<PlanSummary> =>
    request('/plan/summary/'),

  recomputeProjection: (): Promise<{ message: string; summary: Partial<NetWorthProjection> }> =>
    request('/plan/summary/recompute/', { method: 'POST' }),

  getProfile: (): Promise<UserProfile> =>
    request('/plan/profile/'),

  createProfile: (data: Partial<UserProfile>): Promise<UserProfile> =>
    request('/plan/profile/', { method: 'POST', body: JSON.stringify(data) }),

  updateProfile: (id: number, data: Partial<UserProfile>): Promise<UserProfile> =>
    request(`/plan/profile/${id}/`, { method: 'PATCH', body: JSON.stringify(data) }),

  getRates: (): Promise<RateAssumptions> =>
    request('/plan/rates/'),

  updateRates: (data: Partial<RateAssumptions>): Promise<RateAssumptions> =>
    request('/plan/rates/1/', { method: 'PATCH', body: JSON.stringify(data) }),

  getAccounts: (): Promise<AssetAccount[]> =>
    request('/plan/asset-accounts/'),

  createAccount: (data: Partial<AssetAccount>): Promise<AssetAccount> =>
    request('/plan/asset-accounts/', { method: 'POST', body: JSON.stringify(data) }),

  updateAccount: (id: number, data: Partial<AssetAccount>): Promise<AssetAccount> =>
    request(`/plan/asset-accounts/${id}/`, { method: 'PATCH', body: JSON.stringify(data) }),

  deleteAccount: (id: number): Promise<void> =>
    request(`/plan/asset-accounts/${id}/`, { method: 'DELETE' }),

  getDebts: (): Promise<Debt[]> =>
    request('/plan/debts/'),

  createDebt: (data: Partial<Debt>): Promise<Debt> =>
    request('/plan/debts/', { method: 'POST', body: JSON.stringify(data) }),

  updateDebt: (id: number, data: Partial<Debt>): Promise<Debt> =>
    request(`/plan/debts/${id}/`, { method: 'PATCH', body: JSON.stringify(data) }),

  deleteDebt: (id: number): Promise<void> =>
    request(`/plan/debts/${id}/`, { method: 'DELETE' }),

  getProperties: (): Promise<Property[]> =>
    request('/plan/properties/'),

  createProperty: (data: Partial<Property>): Promise<Property> =>
    request('/plan/properties/', { method: 'POST', body: JSON.stringify(data) }),

  updateProperty: (id: number, data: Partial<Property>): Promise<Property> =>
    request(`/plan/properties/${id}/`, { method: 'PATCH', body: JSON.stringify(data) }),

  deleteProperty: (id: number): Promise<void> =>
    request(`/plan/properties/${id}/`, { method: 'DELETE' }),

  getIncomeStreams: (): Promise<IncomeStream[]> =>
    request('/plan/income-streams/'),

  createIncomeStream: (data: Partial<IncomeStream>): Promise<IncomeStream> =>
    request('/plan/income-streams/', { method: 'POST', body: JSON.stringify(data) }),

  updateIncomeStream: (id: number, data: Partial<IncomeStream>): Promise<IncomeStream> =>
    request(`/plan/income-streams/${id}/`, { method: 'PATCH', body: JSON.stringify(data) }),

  deleteIncomeStream: (id: number): Promise<void> =>
    request(`/plan/income-streams/${id}/`, { method: 'DELETE' }),

  getExpenses: (): Promise<ExpenseItem[]> =>
    request('/plan/expenses/'),

  createExpense: (data: Partial<ExpenseItem>): Promise<ExpenseItem> =>
    request('/plan/expenses/', { method: 'POST', body: JSON.stringify(data) }),

  updateExpense: (id: number, data: Partial<ExpenseItem>): Promise<ExpenseItem> =>
    request(`/plan/expenses/${id}/`, { method: 'PATCH', body: JSON.stringify(data) }),

  deleteExpense: (id: number): Promise<void> =>
    request(`/plan/expenses/${id}/`, { method: 'DELETE' }),

  getEstatePlan: (): Promise<EstatePlan> =>
    request('/plan/estate-plan/'),

  updateEstatePlan: (data: Partial<EstatePlan>): Promise<EstatePlan> =>
    request('/plan/estate-plan/1/', { method: 'PATCH', body: JSON.stringify(data) }),

  getLifeEvents: (): Promise<LifeEvent[]> =>
    request('/plan/life-events/'),

  createLifeEvent: (data: Partial<LifeEvent>): Promise<LifeEvent> =>
    request('/plan/life-events/', { method: 'POST', body: JSON.stringify(data) }),

  deleteLifeEvent: (id: number): Promise<void> =>
    request(`/plan/life-events/${id}/`, { method: 'DELETE' }),
};

// ─── Named exports for backward compatibility with apiService.ts ──────────────
export const getPlanSummary    = planService.getSummary;
export const recomputeProjection = planService.recomputeProjection;
export const getPlanProfile    = planService.getProfile;
export const getRates          = planService.getRates;
export const getAccounts       = planService.getAccounts;
export const getDebts          = planService.getDebts;
export const getProperties     = planService.getProperties;
export const getIncomeStreams   = planService.getIncomeStreams;
export const getExpenses       = planService.getExpenses;
export const getEstatePlan     = planService.getEstatePlan;
export const getLifeEvents     = planService.getLifeEvents;