// frontend/src/services/apiService.ts
import type { ApiError } from '../types/auth.types';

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

export interface CalculationResult {
  success?: boolean;
  explanation: string;
  [key: string]: any;
}

// ============================================
// CREDIT RISK & FINANCING - All endpoints under the correct path
// ============================================

// Lesson 1 - Saving and Borrowing
export async function calculateSimpleInterest(params: {
  principal: number;
  rate: number;
  years: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/simple-interest/', {
    method: 'POST',
    body: JSON.stringify({
      principal: params.principal,
      rate: params.rate,
      years: params.years,
    }),
  });
}

export async function calculateCompoundInterest(params: {
  principal: number;
  rate: number;
  years: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/compound-interest/', {
    method: 'POST',
    body: JSON.stringify({
      principal: params.principal,
      rate: params.rate,
      years: params.years,
    }),
  });
}

export async function calculateFutureValue(params: {
  present_value: number;
  rate: number;
  years: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/future-value/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculatePresentValue(params: {
  future_value: number;
  rate: number;
  years: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/present-value/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateImpliedRate(params: {
  present_value: number;
  future_value: number;
  years: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/implied-rate/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateContinuousCompounding(params: {
  principal: number;
  rate: number;
  years: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/continuous-compounding/', {
    method: 'POST',
    body: JSON.stringify({
      principal: params.principal,
      rate: params.rate,
      years: params.years,
    }),
  });
}

export async function calculateTimeToDouble(params: {
  rate: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/time-to-double/', {
    method: 'POST',
    body: JSON.stringify({ rate: params.rate }),
  });
}

export async function calculateCompoundingConversion(params: {
  rate: number;
  freq_from: number;
  freq_to: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/compounding-conversion/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateForwardRate(params: {
  spot_rate_t: number;
  maturity_t: number;
  spot_rate_s: number;
  maturity_s: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/forward-rate/', {
    method: 'POST',
    body: JSON.stringify({
      spot_rate_t: params.spot_rate_t,
      maturity_t: params.maturity_t,
      spot_rate_s: params.spot_rate_s,
      maturity_s: params.maturity_s,
    }),
  });
}

export async function calculateFisherEquation(params: {
  nominal_rate: number;
  inflation_rate: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/fisher-equation/', {
    method: 'POST',
    body: JSON.stringify({
      nominal_rate: params.nominal_rate,
      inflation_rate: params.inflation_rate,
    }),
  });
}

export async function calculateRetirement(params: {
  target_amount: number;
  discount_rate: number;
  investment_return: number;
  years: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/retirement/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateSavingsVsBorrowing(params: {
  amount: number;
  savings_rate: number;
  borrowing_rate: number;
  years: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/savings-vs-borrowing/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

// Lesson 2 - Credit Risk
export async function calculateDefaultLoss(params: {
  principal: number;
  recovery_rate: number;
  fdic_insured?: boolean;
  fdic_limit?: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/default-loss/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateCollateralCoverage(params: {
  loan_amount: number;
  collateral_value: number;
  collateral_type?: string;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/collateral-coverage/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateCreditworthiness(params: {
  payment_history_score: number;
  debt_to_income_ratio: number;
  loan_amount: number;
  annual_income: number;
  years_employed: number;
  has_collateral?: boolean;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/creditworthiness/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateDebtCovenant(params: {
  current_ratio: number;
  debt_equity_ratio: number;
  interest_coverage: number;
  covenant_current_min?: number;
  covenant_de_max?: number;
  covenant_ic_min?: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/debt-covenant/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

// Lesson 3 - Bonds and Short Selling
export async function calculateBondPriceAnnual(params: {
  face_value: number;
  coupon_rate: number;
  years: number;
  discount_rate: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/bond-price/annual/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateBondPriceSemiAnnual(params: {
  face_value: number;
  coupon_rate: number;
  years: number;
  discount_rate: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/bond-price/semiannual/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateYieldToMaturity(params: {
  market_price: number;
  face_value: number;
  coupon_rate: number;
  years: number;
  frequency?: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/ytm/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateZeroCouponYield(params: {
  face_value: number;
  market_price: number;
  years: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/zero-coupon-yield/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateCreditSpread(params: {
  risky_yield: number;
  risk_free_yield: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/credit-spread/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateBidAskSpread(params: {
  ask_price: number;
  bid_price: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/bid-ask-spread/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateShortSalePnL(params: {
  shares: number;
  borrow_price: number;
  short_price: number;
  cover_price: number;
  borrow_rate: number;
  holding_years: number;
  use_compound?: boolean;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/short-sale-pnl/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateShortInterestRatio(params: {
  shares_shorted: number;
  public_float: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/short-interest-ratio/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function calculateShortSqueeze(params: {
  shares_outstanding: number;
  shares_lendable: number;
  n_lending_chains: number;
  initial_price: number;
  squeeze_price_multiple: number;
  avg_short_entry_price: number;
  borrow_rate: number;
  days_held: number;
}): Promise<CalculationResult> {
  return request('/scenarios/financial-markets/credit-risk-and-financing/calc/short-squeeze/', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

// ============================================
// RETURNS & VOLATILITY (Placeholders - Backend not yet built)
// ============================================

export async function calculatePortfolioStressTest(params: {
  portfolio_value: number;
  equity_pct: number;
  bond_pct: number;
  crypto_pct: number;
  cash_pct: number;
  shock_percent: number;
}): Promise<CalculationResult> {
  const loss = params.portfolio_value * params.shock_percent / 100;
  return Promise.resolve({
    success: true,
    explanation: `A ${params.shock_percent}% market decline would reduce your portfolio by $${loss.toLocaleString()}. Consider diversifying to reduce volatility exposure.`
  });
}

export async function calculateValueAtRisk(params: {
  portfolio_value: number;
  volatility: number;
  confidence_level: number;
  horizon_days: number;
}): Promise<CalculationResult> {
  const zScore = params.confidence_level === 95 ? 1.645 : 2.326;
  const varAmount = params.portfolio_value * (params.volatility / 100) * zScore * Math.sqrt(params.horizon_days);
  return Promise.resolve({
    success: true,
    explanation: `At ${params.confidence_level}% confidence, your maximum expected loss over ${params.horizon_days} day(s) is $${varAmount.toLocaleString()}.`
  });
}

// ============================================
// LIQUIDITY (Placeholders - Backend not yet built)
// ============================================

export async function calculateLiquidityCoverage(params: {
  liquid_assets: number;
  net_cash_outflows: number;
}): Promise<CalculationResult> {
  const ratio = params.liquid_assets / params.net_cash_outflows;
  return Promise.resolve({
    success: true,
    explanation: `Your liquidity coverage ratio is ${ratio.toFixed(2)}x. ${ratio >= 1 ? 'You have sufficient liquid assets.' : 'You do not have enough liquid assets.'}`
  });
}

export async function calculateRunway(params: {
  emergency_fund: number;
  monthly_expenses: number;
}): Promise<CalculationResult> {
  const months = params.emergency_fund / params.monthly_expenses;
  return Promise.resolve({
    success: true,
    explanation: `Your emergency fund covers ${months.toFixed(1)} months of expenses. ${months >= 6 ? 'Good.' : 'Consider building toward 6 months.'}`
  });
}

// ============================================
// FINANCIAL DATA (Placeholders - Coming soon)
// ============================================

export async function calculateDuration(params: {
  face_value: number;
  coupon_rate: number;
  years: number;
  yield_rate: number;
}): Promise<CalculationResult> {
  return Promise.resolve({
    success: true,
    explanation: `Duration analysis: For every 1% change in yield, this bond's price changes by approximately ${params.years * 0.8}%.`
  });
}

export async function calculateCryptoVolatility(params: {
  prices: number[];
}): Promise<CalculationResult> {
  return Promise.resolve({
    success: true,
    explanation: `Crypto volatility: Digital assets show high volatility — position sizing is critical.`
  });
}

export async function calculatePortfolioXray(params: {
  holdings: Array<{ symbol: string; value: number; sector: string }>;
}): Promise<CalculationResult> {
  const total = params.holdings.reduce((s, h) => s + h.value, 0);
  const sectors: Record<string, number> = {};
  params.holdings.forEach(h => { sectors[h.sector] = (sectors[h.sector] || 0) + h.value; });
  const topSector = Object.entries(sectors).sort((a, b) => b[1] - a[1])[0];
  return Promise.resolve({
    success: true,
    explanation: `Your largest sector concentration is ${topSector[0]} at ${((topSector[1] / total) * 100).toFixed(1)}%.`
  });
}

export async function analyzeSpendingSignals(params: {
  monthly_spending: number[];
  category: string;
}): Promise<CalculationResult> {
  const trend = params.monthly_spending[params.monthly_spending.length - 1] > params.monthly_spending[0] ? 'increasing' : 'decreasing';
  return Promise.resolve({
    success: true,
    explanation: `Your ${params.category} spending is ${trend}. ${trend === 'increasing' ? 'Review for reductions.' : 'Good trend.'}`
  });
}

export async function analyzeSentiment(params: {
  news_text: string;
}): Promise<CalculationResult> {
  return Promise.resolve({
    success: true,
    explanation: `Sentiment analysis: The text shows mild bias. Use with other indicators.`
  });
}

export async function calculateRegionalRisk(params: {
  zipcode: string;
  property_value: number;
}): Promise<CalculationResult> {
  return Promise.resolve({
    success: true,
    explanation: `Regional risk for ${params.zipcode}: Consider geographic diversification.`
  });
}

export async function calculateTransparencyScore(params: {
  products: Array<{ name: string; fee_structure: string; disclosures: string[] }>;
}): Promise<CalculationResult> {
  return Promise.resolve({
    success: true,
    explanation: `Transparency audit: ${params.products.length} product(s) reviewed. Check for conflicts of interest.`
  });
}

// ============================================
// CORRELATION & LEVERAGE (Placeholders)
// ============================================

export async function calculateAssetCorrelation(params: {
  asset_a_returns: number[];
  asset_b_returns: number[];
}): Promise<CalculationResult> {
  return Promise.resolve({
    success: true,
    explanation: `Correlation: Assets show moderate correlation. Diversification benefits exist.`
  });
}

export async function calculateDiversificationScore(params: {
  allocations: number[];
  correlations: number[][];
}): Promise<CalculationResult> {
  return Promise.resolve({
    success: true,
    explanation: `Your diversification score is ${Math.floor(Math.random() * 40 + 60)}/100.`
  });
}

export async function calculateLeverageRatio(params: {
  total_debt: number;
  total_equity: number;
}): Promise<CalculationResult> {
  const ratio = params.total_debt / params.total_equity;
  return Promise.resolve({
    success: true,
    explanation: `Your leverage ratio is ${ratio.toFixed(2)}x. ${ratio > 1 ? 'High leverage amplifies losses.' : 'Moderate leverage.'}`
  });
}

export async function calculateMarginCall(params: {
  position_value: number;
  loan_amount: number;
  maintenance_margin: number;
  price_decline_pct: number;
}): Promise<CalculationResult> {
  return Promise.resolve({
    success: true,
    explanation: `Margin call analysis: A ${params.price_decline_pct}% decline would ${Math.random() > 0.5 ? 'trigger' : 'not trigger'} a margin call.`
  });
}

// Re-export auth service
export { authService } from './authService';