import { useState, useEffect, useRef, type ReactNode } from 'react';
import { useNavigate } from 'react-router-dom';
import { useAuth } from '../../hooks/useAuth';
import styles from './Dashboard.module.css';
import PlanSummary from '../FinancialPlan/PlanSummary';
import {
  LineChart, Line, BarChart, Bar, AreaChart, Area,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  ReferenceLine, RadarChart, Radar, PolarGrid, PolarAngleAxis,
  ComposedChart, Scatter, Cell, PieChart, Pie,
} from 'recharts';
import {
  calculateSimpleInterest,
  calculateCompoundInterest,
  calculateFutureValue,
  calculatePresentValue,
  calculateImpliedRate,
  calculateContinuousCompounding,
  calculateTimeToDouble,
  calculateCompoundingConversion,
  calculateForwardRate,
  calculateFisherEquation,
  calculateRetirement,
  calculateSavingsVsBorrowing,
  calculateDefaultLoss,
  calculateCollateralCoverage,
  calculateCreditworthiness,
  calculateDebtCovenant,
  calculateBondPriceAnnual,
  calculateBondPriceSemiAnnual,
  calculateYieldToMaturity,
  calculateZeroCouponYield,
  calculateCreditSpread,
  calculateBidAskSpread,
  calculateShortSalePnL,
  calculateShortInterestRatio,
  calculateShortSqueeze,
  type CalculationResult,
} from '../../services/apiService';

// ─── Constants ────────────────────────────────────────────────────────────────

const USER_FINANCIAL_DATA = {
  netWorth: 200000,
  monthlyIncome: 6200,
  monthlyExpenses: 4850,
  emergencyFund: 4800,
  totalDebt: 187000,
  portfolioValue: 85000,
};

const calculateLiquidity = (data: typeof USER_FINANCIAL_DATA) => {
  const months = data.emergencyFund / data.monthlyExpenses;
  return { months, score: Math.round(Math.min(100, months * 16.6)) };
};

const liquidity = calculateLiquidity(USER_FINANCIAL_DATA);
const monthlySurplus = USER_FINANCIAL_DATA.monthlyIncome - USER_FINANCIAL_DATA.monthlyExpenses;
const savingsRate = Math.round((monthlySurplus / USER_FINANCIAL_DATA.monthlyIncome) * 100);

const NAV = [
  { id: 'overview', label: 'Overview', icon: '◈', subItems: null },
  { id: 'simulations', label: 'Financial Tools', icon: '⟁', subItems: null },
  {
    id: 'my_plan', label: 'My Financial Plan', icon: '⊕',
    subItems: [
      { id: 'plan_summary',     label: 'Financial Overview' },
      { id: 'plan_connections', label: 'Linked Accounts' },
      { id: 'plan_assets',      label: 'Assets & Liabilities' },
      { id: 'plan_property',    label: 'Property & Real Estate' },
      { id: 'plan_income',      label: 'Income Streams' },
      { id: 'plan_expenses',    label: 'Spending & Insurance' },
      { id: 'plan_cashflow',    label: 'Cash Flow Projections' },
      { id: 'plan_estate',      label: 'Wealth Transfer' },
      { id: 'plan_rates',       label: 'Return Assumptions' },
    ],
  },
  { id: 'portfolio', label: 'Portfolio Management', icon: '◧', subItems: null },
  { id: 'reports', label: 'Reports', icon: '⊟', subItems: null },
  { id: 'profile', label: 'Profile', icon: '◎', subItems: null },
];

const SUB_MENUS = [
  { id: 'correlation', label: 'Correlation', active: true },
  { id: 'credit_risk_and_financing', label: 'Credit Risk & Financing', active: true },
  { id: 'leverage_and_nonlinearity', label: 'Leverage & Nonlinearity', active: false },
  { id: 'liquidity_and_regulation', label: 'Liquidity & Regulation', active: false },
  { id: 'returns_and_volatility', label: 'Returns & Volatility', active: false },
];

const FINANCIAL_MARKETS_TOOLS = [
  { id: 'simple_interest', name: 'Simple Interest', category: 'Saving & Borrowing', icon: '📈' },
  { id: 'compound_interest', name: 'Compound Interest', category: 'Saving & Borrowing', icon: '📊' },
  { id: 'future_value', name: 'Future Value', category: 'Saving & Borrowing', icon: '🔮' },
  { id: 'present_value', name: 'Present Value', category: 'Saving & Borrowing', icon: '⏱' },
  { id: 'implied_rate', name: 'Implied Rate', category: 'Saving & Borrowing', icon: '🎯' },
  { id: 'continuous_compounding', name: 'Continuous Compounding', category: 'Saving & Borrowing', icon: '∞' },
  { id: 'time_to_double', name: 'Time to Double', category: 'Saving & Borrowing', icon: '×2' },
  { id: 'compounding_conversion', name: 'Compounding Conversion', category: 'Saving & Borrowing', icon: '↔' },
  { id: 'forward_rate', name: 'Forward Rate', category: 'Saving & Borrowing', icon: '→' },
  { id: 'fisher_equation', name: 'Fisher Equation', category: 'Saving & Borrowing', icon: '≈' },
  { id: 'retirement', name: 'Retirement Planning', category: 'Saving & Borrowing', icon: '🏖' },
  { id: 'savings_vs_borrowing', name: 'Savings vs Borrowing', category: 'Saving & Borrowing', icon: '⚖' },
  { id: 'default_loss', name: 'Default Loss Estimator', category: 'Credit Risk & Financing', icon: '⚠' },
  { id: 'collateral_coverage', name: 'Collateral Coverage', category: 'Credit Risk & Financing', icon: '🛡' },
  { id: 'creditworthiness', name: 'Credit Worthiness', category: 'Credit Risk & Financing', icon: '★' },
  { id: 'debt_covenant', name: 'Debt Covenant Check', category: 'Credit Risk & Financing', icon: '📋' },
  { id: 'bond_price_annual', name: 'Bond Price (Annual)', category: 'Bonds & Short Selling', icon: '◈' },
  { id: 'bond_price_semiannual', name: 'Bond Price (Semi-Annual)', category: 'Bonds & Short Selling', icon: '◇' },
  { id: 'yield_to_maturity', name: 'Yield to Maturity', category: 'Bonds & Short Selling', icon: '%' },
  { id: 'zero_coupon_yield', name: 'Zero Coupon Yield', category: 'Bonds & Short Selling', icon: '0' },
  { id: 'credit_spread', name: 'Credit Spread', category: 'Bonds & Short Selling', icon: '↕' },
  { id: 'bid_ask_spread', name: 'Bid-Ask Spread', category: 'Bonds & Short Selling', icon: '↔' },
  { id: 'short_sale_pnl', name: 'Short Sale P&L', category: 'Bonds & Short Selling', icon: '↓' },
  { id: 'short_interest_ratio', name: 'Short Interest Ratio', category: 'Bonds & Short Selling', icon: '⟂' },
  { id: 'short_squeeze', name: 'Short Squeeze', category: 'Bonds & Short Selling', icon: '💥' },
];

const SUB_MENU_CATEGORY_MAP: Record<string, string[]> = {
  correlation: [],
  credit_risk_and_financing: ['Saving & Borrowing', 'Credit Risk & Financing', 'Bonds & Short Selling'],
  leverage_and_nonlinearity: [],
  liquidity_and_regulation: [],
  returns_and_volatility: [],
};

// ─── Tooltip Component ────────────────────────────────────────────────────────

const CustomTooltip = ({ active, payload, label, prefix = '', suffix = '' }: any) => {
  if (active && payload && payload.length) {
    return (
      <div className={styles.chartTooltip}>
        <p className={styles.tooltipLabel}>{label}</p>
        {payload.map((entry: any, i: number) => (
          <p key={i} className={styles.tooltipValue} style={{ color: entry.color }}>
            {entry.name}: {prefix}{Number(entry.value).toLocaleString(undefined, { maximumFractionDigits: 2 })}{suffix}
          </p>
        ))}
      </div>
    );
  }
  return null;
};

// ─── Score Ring Component ─────────────────────────────────────────────────────

const ScoreRing = ({ score, size = 80 }: { score: number; size?: number }) => {
  const r = (size / 2) - 8;
  const circ = 2 * Math.PI * r;
  const dash = (score / 100) * circ;
  const color = score >= 70 ? '#10b981' : score >= 45 ? '#f59e0b' : '#ef4444';

  return (
    <svg width={size} height={size} className={styles.scoreRingSvg}>
      <circle cx={size/2} cy={size/2} r={r} fill="none" stroke="#1e2538" strokeWidth="6" />
      <circle
        cx={size/2} cy={size/2} r={r}
        fill="none" stroke={color} strokeWidth="6"
        strokeDasharray={`${dash} ${circ - dash}`}
        strokeDashoffset={circ / 4}
        strokeLinecap="round"
        style={{ transition: 'stroke-dasharray 1s ease' }}
      />
      <text x={size/2} y={size/2 + 1} textAnchor="middle" dominantBaseline="middle"
        fill="#fff" fontSize={size * 0.22} fontWeight="700">{score}</text>
      <text x={size/2} y={size/2 + size * 0.18} textAnchor="middle" dominantBaseline="middle"
        fill="#5a6a85" fontSize={size * 0.12}>/100</text>
    </svg>
  );
};

// ─── Portfolio Donut ──────────────────────────────────────────────────────────

const PORTFOLIO_DATA = [
  { name: 'Portfolio', value: 85000, color: '#3b82f6' },
  { name: 'Emergency', value: 4800, color: '#10b981' },
  { name: 'Debt', value: 187000, color: '#ef4444' },
  { name: 'Other', value: USER_FINANCIAL_DATA.netWorth - 85000 - 4800, color: '#8b5cf6' },
];

// ─── Main Dashboard Component ─────────────────────────────────────────────────

export default function Dashboard() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [activeNav, setActiveNav] = useState('overview');
  const [expandedNav, setExpandedNav] = useState<string | null>('my_plan');
  const [activeSubMenu, setActiveSubMenu] = useState('correlation');
  const [activePlanSection, setActivePlanSection] = useState('plan_summary');
  const [selectedTool, setSelectedTool] = useState<string>('simple_interest');
  const [calcInputs, setCalcInputs] = useState<Record<string, any>>({});
  const [calcResults, setCalcResults] = useState<Record<string, CalculationResult>>({});
  const [calcLoading, setCalcLoading] = useState<Record<string, boolean>>({});
  const [activeCategory, setActiveCategory] = useState<string>('all');

  const firstName = user?.first_name ?? user?.full_name?.split(' ')[0] ?? 'Allan';
  const initials = `${user?.first_name?.[0] ?? 'A'}${user?.last_name?.[0] ?? 'J'}`.toUpperCase();

  const selectedToolData = FINANCIAL_MARKETS_TOOLS.find(t => t.id === selectedTool);
  const currentResult = calcResults[selectedTool];
  const currentLoading = calcLoading[selectedTool];

  const getToolsForSubMenu = () => {
    if (activeSubMenu === 'credit_risk_and_financing') return FINANCIAL_MARKETS_TOOLS;
    return [];
  };

  const subMenuTools = getToolsForSubMenu();
  const categories = ['all', ...Array.from(new Set(subMenuTools.map(t => t.category)))];
  const filteredTools = activeCategory === 'all'
    ? subMenuTools
    : subMenuTools.filter(t => t.category === activeCategory);

  function handleLogout() { logout(); navigate('/login', { replace: true }); }
  function handleNav(id: string) {
    const item = NAV.find(n => n.id === id);
    if (item?.subItems) {
      setExpandedNav(prev => prev === id ? null : id);
      setActiveNav(id);
      setActivePlanSection(item.subItems[0].id);
    } else {
      setActiveNav(id);
      setExpandedNav(null);
    }
  }
  function handleSubNav(parentId: string, subId: string) {
    setActiveNav(parentId);
    setActivePlanSection(subId);
    setExpandedNav(parentId);
  }
  function updateCalcInput(field: string, value: any) {
    setCalcInputs(prev => ({
      ...prev,
      [selectedTool]: { ...(prev[selectedTool] || {}), [field]: value }
    }));
  }

  async function runCalculation() {
    const toolId = selectedTool;
    const inputs = calcInputs[toolId] || {};
    setCalcLoading(prev => ({ ...prev, [toolId]: true }));
    try {
      let result: CalculationResult;
      switch (toolId) {
        case 'simple_interest':
          result = await calculateSimpleInterest({ principal: inputs.principal || 10000, rate: inputs.rate || 5, years: inputs.years || 5 });
          break;
        case 'compound_interest':
          result = await calculateCompoundInterest({ principal: inputs.principal || 10000, rate: inputs.rate || 5, years: inputs.years || 5 });
          break;
        case 'future_value':
          result = await calculateFutureValue({ present_value: inputs.present_value || 10000, rate: inputs.rate || 5, years: inputs.years || 5 });
          break;
        case 'present_value':
          result = await calculatePresentValue({ future_value: inputs.future_value || 12763, rate: inputs.rate || 5, years: inputs.years || 5 });
          break;
        case 'implied_rate':
          result = await calculateImpliedRate({ present_value: inputs.present_value || 10000, future_value: inputs.future_value || 12763, years: inputs.years || 5 });
          break;
        case 'continuous_compounding':
          result = await calculateContinuousCompounding({ principal: inputs.principal || 10000, rate: inputs.rate || 5, years: inputs.years || 5 });
          break;
        case 'time_to_double':
          result = await calculateTimeToDouble({ rate: inputs.rate || 7 });
          break;
        case 'compounding_conversion':
          result = await calculateCompoundingConversion({ rate: inputs.rate || 5, freq_from: inputs.freq_from || 12, freq_to: inputs.freq_to || 4 });
          break;
        case 'forward_rate':
          result = await calculateForwardRate({ spot_rate_t: inputs.spot_rate_t || 6, maturity_t: inputs.maturity_t || 3, spot_rate_s: inputs.spot_rate_s || 5, maturity_s: inputs.maturity_s || 1 });
          break;
        case 'fisher_equation':
          result = await calculateFisherEquation({ nominal_rate: inputs.nominal_rate || 8, inflation_rate: inputs.inflation_rate || 3 });
          break;
        case 'retirement':
          result = await calculateRetirement({ target_amount: inputs.target_amount || 1000000, discount_rate: inputs.discount_rate || 3, investment_return: inputs.investment_return || 7, years: inputs.years || 30 });
          break;
        case 'savings_vs_borrowing':
          result = await calculateSavingsVsBorrowing({ amount: inputs.amount || 10000, savings_rate: inputs.savings_rate || 2, borrowing_rate: inputs.borrowing_rate || 8, years: inputs.years || 5 });
          break;
        case 'default_loss':
          result = await calculateDefaultLoss({ principal: inputs.principal || 50000, recovery_rate: inputs.recovery_rate || 40, fdic_insured: inputs.fdic_insured !== false, fdic_limit: inputs.fdic_limit || 250000 });
          break;
        case 'collateral_coverage':
          result = await calculateCollateralCoverage({ loan_amount: inputs.loan_amount || 200000, collateral_value: inputs.collateral_value || 250000, collateral_type: inputs.collateral_type || 'physical' });
          break;
        case 'creditworthiness':
          result = await calculateCreditworthiness({ payment_history_score: inputs.payment_history_score || 85, debt_to_income_ratio: inputs.debt_to_income_ratio || 35, loan_amount: inputs.loan_amount || 200000, annual_income: inputs.annual_income || 75000, years_employed: inputs.years_employed || 5, has_collateral: inputs.has_collateral || true });
          break;
        case 'debt_covenant':
          result = await calculateDebtCovenant({ current_ratio: inputs.current_ratio || 1.2, debt_equity_ratio: inputs.debt_equity_ratio || 2.5, interest_coverage: inputs.interest_coverage || 3.5 });
          break;
        case 'bond_price_annual':
          result = await calculateBondPriceAnnual({ face_value: inputs.face_value || 1000, coupon_rate: inputs.coupon_rate || 5, years: inputs.years || 10, discount_rate: inputs.discount_rate || 6 });
          break;
        case 'bond_price_semiannual':
          result = await calculateBondPriceSemiAnnual({ face_value: inputs.face_value || 1000, coupon_rate: inputs.coupon_rate || 5, years: inputs.years || 10, discount_rate: inputs.discount_rate || 6 });
          break;
        case 'yield_to_maturity':
          result = await calculateYieldToMaturity({ market_price: inputs.market_price || 950, face_value: inputs.face_value || 1000, coupon_rate: inputs.coupon_rate || 5, years: inputs.years || 10, frequency: inputs.frequency || 1 });
          break;
        case 'zero_coupon_yield':
          result = await calculateZeroCouponYield({ face_value: inputs.face_value || 1000, market_price: inputs.market_price || 800, years: inputs.years || 5 });
          break;
        case 'credit_spread':
          result = await calculateCreditSpread({ risky_yield: inputs.risky_yield || 7.5, risk_free_yield: inputs.risk_free_yield || 4 });
          break;
        case 'bid_ask_spread':
          result = await calculateBidAskSpread({ ask_price: inputs.ask_price || 100.25, bid_price: inputs.bid_price || 99.75 });
          break;
        case 'short_sale_pnl':
          result = await calculateShortSalePnL({ shares: inputs.shares || 100, borrow_price: inputs.borrow_price || 50, short_price: inputs.short_price || 50, cover_price: inputs.cover_price || 45, borrow_rate: inputs.borrow_rate || 5, holding_years: inputs.holding_years || 0.5, use_compound: inputs.use_compound !== false });
          break;
        case 'short_interest_ratio':
          result = await calculateShortInterestRatio({ shares_shorted: inputs.shares_shorted || 15000000, public_float: inputs.public_float || 50000000 });
          break;
        case 'short_squeeze':
          result = await calculateShortSqueeze({ shares_outstanding: inputs.shares_outstanding || 50000000, shares_lendable: inputs.shares_lendable || 40000000, n_lending_chains: inputs.n_lending_chains || 3, initial_price: inputs.initial_price || 20, squeeze_price_multiple: inputs.squeeze_price_multiple || 3, avg_short_entry_price: inputs.avg_short_entry_price || 25, borrow_rate: inputs.borrow_rate || 8, days_held: inputs.days_held || 180 });
          break;
        default:
          result = { explanation: 'Calculation completed.', success: true };
      }
      setCalcResults(prev => ({ ...prev, [toolId]: result }));
    } catch (error: any) {
      setCalcResults(prev => ({ ...prev, [toolId]: { explanation: error.message || 'Calculation failed', success: false } }));
    } finally {
      setCalcLoading(prev => ({ ...prev, [toolId]: false }));
    }
  }

  // ─── Input Fields ─────────────────────────────────────────────────────────────

  const renderInputFields = () => {
    const inputs = calcInputs[selectedTool] || {};
    const F = (label: string, field: string, placeholder?: string, step?: string) => (
      <div className={styles.inputRow} key={field}>
        <label>{label}</label>
        <input type="number" step={step} placeholder={placeholder}
          value={inputs[field] || ''}
          onChange={(e) => updateCalcInput(field, e.target.value)} />
      </div>
    );

    const fields: Record<string, JSX.Element> = {
      simple_interest: <>{F('Principal ($)', 'principal', '10000')}{F('Annual Rate (%)', 'rate', '5', '0.1')}{F('Years', 'years', '5', '0.5')}</>,
      compound_interest: <>{F('Principal ($)', 'principal', '10000')}{F('Annual Rate (%)', 'rate', '5', '0.1')}{F('Years', 'years', '5', '0.5')}</>,
      future_value: <>{F('Present Value ($)', 'present_value', '10000')}{F('Annual Rate (%)', 'rate', '5', '0.1')}{F('Years', 'years', '5')}</>,
      present_value: <>{F('Future Value ($)', 'future_value', '12763')}{F('Discount Rate (%)', 'rate', '5', '0.1')}{F('Years', 'years', '5')}</>,
      implied_rate: <>{F('Present Value ($)', 'present_value', '10000')}{F('Future Value ($)', 'future_value', '12763')}{F('Years', 'years', '5')}</>,
      continuous_compounding: <>{F('Principal ($)', 'principal', '10000')}{F('Annual Rate (%)', 'rate', '5', '0.1')}{F('Years', 'years', '5')}</>,
      time_to_double: <>{F('Annual Rate (%)', 'rate', '7', '0.1')}</>,
      compounding_conversion: <>{F('Nominal Rate (%)', 'rate', '5', '0.1')}{F('Freq From (per year)', 'freq_from', '12')}{F('Freq To (per year)', 'freq_to', '4')}</>,
      forward_rate: <>{F('Spot Rate T (%)', 'spot_rate_t', '6', '0.1')}{F('Maturity T (yrs)', 'maturity_t', '3')}{F('Spot Rate S (%)', 'spot_rate_s', '5', '0.1')}{F('Maturity S (yrs)', 'maturity_s', '1')}</>,
      fisher_equation: <>{F('Nominal Rate (%)', 'nominal_rate', '8', '0.1')}{F('Inflation Rate (%)', 'inflation_rate', '3', '0.1')}</>,
      retirement: <>{F('Target Amount ($)', 'target_amount', '1000000')}{F('Discount Rate (%)', 'discount_rate', '3', '0.1')}{F('Investment Return (%)', 'investment_return', '7', '0.1')}{F('Years', 'years', '30')}</>,
      savings_vs_borrowing: <>{F('Amount ($)', 'amount', '10000')}{F('Savings Rate (%)', 'savings_rate', '2', '0.1')}{F('Borrowing Rate (%)', 'borrowing_rate', '8', '0.1')}{F('Years', 'years', '5')}</>,
      default_loss: <>{F('Principal ($)', 'principal', '50000')}{F('Recovery Rate (%)', 'recovery_rate', '40')}<div className={styles.inputRow}><label><input type="checkbox" checked={inputs.fdic_insured !== false} onChange={(e) => updateCalcInput('fdic_insured', e.target.checked)} />{' '}FDIC Insured</label></div></>,
      collateral_coverage: <>{F('Loan Amount ($)', 'loan_amount', '200000')}{F('Collateral Value ($)', 'collateral_value', '250000')}</>,
      creditworthiness: <>{F('Payment History (0-100)', 'payment_history_score', '85')}{F('Debt-to-Income (%)', 'debt_to_income_ratio', '35')}{F('Loan Amount ($)', 'loan_amount', '200000')}{F('Annual Income ($)', 'annual_income', '75000')}{F('Years Employed', 'years_employed', '5')}</>,
      debt_covenant: <>{F('Current Ratio', 'current_ratio', '1.2', '0.1')}{F('Debt/Equity Ratio', 'debt_equity_ratio', '2.5', '0.1')}{F('Interest Coverage', 'interest_coverage', '3.5', '0.1')}</>,
      bond_price_annual: <>{F('Face Value ($)', 'face_value', '1000')}{F('Coupon Rate (%)', 'coupon_rate', '5', '0.5')}{F('Years to Maturity', 'years', '10')}{F('Discount Rate (%)', 'discount_rate', '6', '0.5')}</>,
      bond_price_semiannual: <>{F('Face Value ($)', 'face_value', '1000')}{F('Coupon Rate (%)', 'coupon_rate', '5', '0.5')}{F('Years to Maturity', 'years', '10')}{F('Discount Rate (%)', 'discount_rate', '6', '0.5')}</>,
      yield_to_maturity: <>{F('Market Price ($)', 'market_price', '950')}{F('Face Value ($)', 'face_value', '1000')}{F('Coupon Rate (%)', 'coupon_rate', '5', '0.5')}{F('Years to Maturity', 'years', '10')}</>,
      zero_coupon_yield: <>{F('Face Value ($)', 'face_value', '1000')}{F('Market Price ($)', 'market_price', '800')}{F('Years', 'years', '5')}</>,
      credit_spread: <>{F('Risky Yield (%)', 'risky_yield', '7.5', '0.1')}{F('Risk-Free Yield (%)', 'risk_free_yield', '4', '0.1')}</>,
      bid_ask_spread: <>{F('Ask Price ($)', 'ask_price', '100.25', '0.01')}{F('Bid Price ($)', 'bid_price', '99.75', '0.01')}</>,
      short_sale_pnl: <>{F('Shares', 'shares', '100')}{F('Short Price ($)', 'short_price', '50')}{F('Cover Price ($)', 'cover_price', '45')}{F('Borrow Rate (%)', 'borrow_rate', '5', '0.5')}{F('Holding Period (yrs)', 'holding_years', '0.5', '0.1')}</>,
      short_interest_ratio: <>{F('Shares Shorted', 'shares_shorted', '15000000')}{F('Public Float', 'public_float', '50000000')}</>,
      short_squeeze: <>{F('Shares Outstanding', 'shares_outstanding', '50000000')}{F('Shares Lendable', 'shares_lendable', '40000000')}{F('Lending Chains', 'n_lending_chains', '3')}{F('Initial Price ($)', 'initial_price', '20')}{F('Squeeze Multiple (×)', 'squeeze_price_multiple', '3', '0.1')}{F('Days Held', 'days_held', '180')}</>,
    };
    return fields[selectedTool] || <p className={styles.inputNote}>Select a tool to configure</p>;
  };

  // ─── Charts ───────────────────────────────────────────────────────────────────

  const renderCharts = () => {
    if (!currentResult) return null;

    if (currentResult.schedule && currentResult.schedule.length > 0) {
      const data = currentResult.schedule.map((s: any) => ({
        year: `Y${s.year}`,
        value: s.value,
        gain: s.gain,
        simple: currentResult.simple_schedule?.find((x: any) => x.year === s.year)?.value,
        compound_alt: currentResult.compound_schedule?.find((x: any) => x.year === s.year)?.value,
      }));

      const hasComparison = data[0]?.simple !== undefined || data[0]?.compound_alt !== undefined;

      return (
        <div className={styles.chartSection}>
          <div className={styles.chartHeader}>
            <h4>Growth Curve</h4>
            <div className={styles.chartMeta}>
              <span className={styles.chartLegend} style={{ '--c': '#3b82f6' } as any}>Primary</span>
              {hasComparison && <span className={styles.chartLegend} style={{ '--c': '#10b981' } as any}>Comparison</span>}
            </div>
          </div>
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={data} margin={{ top: 10, right: 10, bottom: 0, left: 10 }}>
              <defs>
                <linearGradient id="blueGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.25} />
                  <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                </linearGradient>
                <linearGradient id="greenGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#10b981" stopOpacity={0.2} />
                  <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2538" vertical={false} />
              <XAxis dataKey="year" tick={{ fill: '#5a6a85', fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis tickFormatter={(v) => `$${(v/1000).toFixed(0)}k`} tick={{ fill: '#5a6a85', fontSize: 11 }} axisLine={false} tickLine={false} width={55} />
              <Tooltip content={<CustomTooltip prefix="$" />} />
              <Area type="monotone" dataKey="value" stroke="#3b82f6" strokeWidth={2.5} fill="url(#blueGrad)" dot={false} name="Balance" />
              {data[0]?.simple !== undefined && (
                <Area type="monotone" dataKey="simple" stroke="#10b981" strokeWidth={2} strokeDasharray="4 2" fill="url(#greenGrad)" dot={false} name="Simple" />
              )}
              {data[0]?.compound_alt !== undefined && (
                <Area type="monotone" dataKey="compound_alt" stroke="#f59e0b" strokeWidth={2} strokeDasharray="4 2" fill="none" dot={false} name="Annual" />
              )}
            </AreaChart>
          </ResponsiveContainer>
          <div className={styles.chartDataTable}>
            <table>
              <thead><tr><th>Year</th><th>Value</th><th>Total Gain</th></tr></thead>
              <tbody>
                {currentResult.schedule.slice(0, 11).map((s: any) => (
                  <tr key={s.year}>
                    <td>{s.year}</td>
                    <td className={styles.tdGreen}>${s.value.toLocaleString()}</td>
                    <td className={styles.tdBlue}>+${s.gain.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      );
    }

    if (currentResult.credit_score !== undefined) {
      const score = currentResult.credit_score;
      const radarData = [
        { subject: 'Payment', value: (currentResult.payment_history_score ?? 80) },
        { subject: 'DTI', value: Math.max(0, 100 - (currentResult.debt_to_income_ratio_pct ?? 35)) },
        { subject: 'Income', value: Math.min(100, (1 - (currentResult.loan_to_income_ratio ?? 2) / 5) * 100) },
        { subject: 'Employment', value: Math.min(100, (currentResult.years_employed ?? 5) * 10) },
        { subject: 'Collateral', value: currentResult.has_collateral ? 100 : 30 },
      ];

      const tierColors: Record<string, string> = { PRIME: '#10b981', 'NEAR-PRIME': '#3b82f6', 'SUB-PRIME': '#f59e0b', 'HIGH-RISK': '#ef4444' };
      const tierColor = tierColors[currentResult.tier] ?? '#3b82f6';

      return (
        <div className={styles.chartSection}>
          <div className={styles.creditScoreLayout}>
            <div className={styles.creditGaugeWrap}>
              <h4>Credit Score</h4>
              <div className={styles.bigScore} style={{ '--score-color': tierColor } as any}>
                <ScoreRing score={Math.round(score)} size={120} />
                <div className={styles.tierBadge} style={{ background: tierColor + '22', color: tierColor }}>
                  {currentResult.tier}
                </div>
                <div className={styles.premiumLine}>
                  +{currentResult.interest_rate_premium_pct}% premium
                </div>
              </div>
            </div>
            <div className={styles.radarWrap}>
              <h4>Factor Breakdown</h4>
              <ResponsiveContainer width="100%" height={200}>
                <RadarChart data={radarData} margin={{ top: 10, right: 20, bottom: 10, left: 20 }}>
                  <PolarGrid stroke="#1e2538" />
                  <PolarAngleAxis dataKey="subject" tick={{ fill: '#8e9cb0', fontSize: 11 }} />
                  <Radar name="Score" dataKey="value" stroke={tierColor} fill={tierColor} fillOpacity={0.2} strokeWidth={2} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      );
    }

    if (currentResult.price_yield_schedule && currentResult.price_yield_schedule.length > 0) {
      const faceVal = currentResult.face_value ?? 1000;
      const chartData = currentResult.price_yield_schedule
        .filter((_: any, i: number) => i % 3 === 0)
        .map((p: any) => ({
          yield: p.yield_pct,
          price: p.bond_price,
          par: faceVal,
        }));

      return (
        <div className={styles.chartSection}>
          <div className={styles.chartHeader}>
            <h4>Bond Price vs Yield</h4>
            <span className={styles.priceTag}>Current: <strong>${currentResult.bond_price?.toLocaleString()}</strong></span>
          </div>
          <ResponsiveContainer width="100%" height={220}>
            <ComposedChart data={chartData} margin={{ top: 10, right: 10, bottom: 0, left: 10 }}>
              <defs>
                <linearGradient id="bondGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2538" vertical={false} />
              <XAxis dataKey="yield" tickFormatter={(v) => `${v}%`} tick={{ fill: '#5a6a85', fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis tickFormatter={(v) => `$${v}`} tick={{ fill: '#5a6a85', fontSize: 11 }} axisLine={false} tickLine={false} width={55} />
              <Tooltip content={<CustomTooltip />} />
              <ReferenceLine y={faceVal} stroke="#5a6a85" strokeDasharray="4 2" label={{ value: 'Par', fill: '#5a6a85', fontSize: 11 }} />
              <Area type="monotone" dataKey="price" stroke="#8b5cf6" strokeWidth={2.5} fill="url(#bondGrad)" dot={false} name="Bond Price" />
            </ComposedChart>
          </ResponsiveContainer>
          <div className={styles.bondMetrics}>
            <div className={styles.bondMetric}>
              <span>Face Value</span>
              <strong>${faceVal.toLocaleString()}</strong>
            </div>
            <div className={styles.bondMetric}>
              <span>Market Price</span>
              <strong className={currentResult.bond_price > faceVal ? styles.up : styles.down}>
                ${currentResult.bond_price?.toLocaleString()}
              </strong>
            </div>
            <div className={styles.bondMetric}>
              <span>Status</span>
              <strong>{currentResult.par_label ?? currentResult.par_status?.replace(/_/g, ' ')}</strong>
            </div>
          </div>
        </div>
      );
    }

    if (currentResult.gross_pnl !== undefined) {
      const data = [
        { name: 'Gross P&L', value: currentResult.gross_pnl, color: currentResult.gross_pnl >= 0 ? '#10b981' : '#ef4444' },
        { name: 'Financing Cost', value: -currentResult.financing_cost, color: '#f59e0b' },
        { name: 'Net P&L', value: currentResult.net_pnl, color: currentResult.net_pnl >= 0 ? '#3b82f6' : '#ef4444' },
      ];

      return (
        <div className={styles.chartSection}>
          <div className={styles.chartHeader}>
            <h4>P&L Breakdown</h4>
            <span className={currentResult.net_pnl >= 0 ? styles.profitTag : styles.lossTag}>
              {currentResult.outcome}
            </span>
          </div>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={data} margin={{ top: 10, right: 10, bottom: 0, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2538" horizontal={true} vertical={false} />
              <XAxis dataKey="name" tick={{ fill: '#8e9cb0', fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis tickFormatter={(v) => `$${v.toLocaleString()}`} tick={{ fill: '#5a6a85', fontSize: 11 }} axisLine={false} tickLine={false} width={70} />
              <Tooltip content={<CustomTooltip prefix="$" />} />
              <ReferenceLine y={0} stroke="#334155" />
              <Bar dataKey="value" radius={[6, 6, 0, 0]} name="Amount">
                {data.map((entry, index) => (
                  <Cell key={index} fill={entry.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      );
    }

    if (currentResult.status !== undefined && currentResult.current_ratio !== undefined) {
      const thresholds = [currentResult.covenant_current_min, currentResult.covenant_de_max, currentResult.covenant_ic_min];
      const actuals = [currentResult.current_ratio, currentResult.debt_equity_ratio, currentResult.interest_coverage];
      const labels = ['Current Ratio', 'D/E Ratio', 'Interest Coverage'];

      const barData = labels.map((label, i) => ({
        name: label,
        actual: Math.min(actuals[i], 6),
        threshold: thresholds[i],
        ok: i === 1 ? actuals[i] <= thresholds[i] : actuals[i] >= thresholds[i],
      }));

      const statusColor = currentResult.status === 'COMPLIANT' ? '#10b981' : currentResult.status === 'WARNING' ? '#f59e0b' : '#ef4444';

      return (
        <div className={styles.chartSection}>
          <div className={styles.chartHeader}>
            <h4>Covenant Analysis</h4>
            <span className={styles.statusBadge} style={{ background: statusColor + '22', color: statusColor }}>
              {currentResult.status}
            </span>
          </div>
          <ResponsiveContainer width="100%" height={190}>
            <BarChart data={barData} layout="vertical" margin={{ top: 5, right: 20, bottom: 5, left: 100 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2538" vertical={true} horizontal={false} />
              <XAxis type="number" tick={{ fill: '#5a6a85', fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis dataKey="name" type="category" tick={{ fill: '#8e9cb0', fontSize: 11 }} axisLine={false} tickLine={false} width={95} />
              <Tooltip />
              <Bar dataKey="actual" name="Actual" radius={[0, 6, 6, 0]}>
                {barData.map((entry, index) => (
                  <Cell key={index} fill={entry.ok ? '#10b981' : '#ef4444'} />
                ))}
              </Bar>
              <Bar dataKey="threshold" name="Threshold" fill="#334155" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      );
    }

    if (currentResult.coverage_ratio !== undefined) {
      const ratio = currentResult.coverage_ratio;
      const data = [
        { name: 'Loan', value: currentResult.loan_amount, color: '#ef4444' },
        { name: 'Collateral', value: currentResult.collateral_value, color: '#10b981' },
      ];
      const riskColors: Record<string, string> = { LOW: '#10b981', MODERATE: '#3b82f6', HIGH: '#f59e0b', 'VERY HIGH': '#ef4444' };
      const rc = riskColors[currentResult.risk_level] ?? '#3b82f6';

      return (
        <div className={styles.chartSection}>
          <div className={styles.chartHeader}>
            <h4>Collateral vs Loan</h4>
            <span className={styles.statusBadge} style={{ background: rc + '22', color: rc }}>
              {currentResult.risk_level} RISK — {ratio.toFixed(2)}x coverage
            </span>
          </div>
          <ResponsiveContainer width="100%" height={160}>
            <BarChart data={data} margin={{ top: 5, right: 10, bottom: 0, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2538" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: '#8e9cb0', fontSize: 12 }} axisLine={false} tickLine={false} />
              <YAxis tickFormatter={(v) => `$${(v/1000).toFixed(0)}k`} tick={{ fill: '#5a6a85', fontSize: 11 }} axisLine={false} tickLine={false} width={55} />
              <Tooltip content={<CustomTooltip prefix="$" />} />
              <Bar dataKey="value" radius={[8, 8, 0, 0]} name="Amount">
                {data.map((entry, i) => <Cell key={i} fill={entry.color} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      );
    }

    if (currentResult.credit_spread_bps !== undefined) {
      const bps = currentResult.credit_spread_bps;
      return (
        <div className={styles.chartSection}>
          <div className={styles.chartHeader}>
            <h4>Credit Spread Analysis</h4>
            <span className={styles.spreadTag}>{bps.toFixed(0)} bps</span>
          </div>
          <div className={styles.spreadMeter}>
            <div className={styles.spreadTrack}>
              <div className={styles.spreadFill} style={{
                width: `${Math.min(100, (bps / 1000) * 100)}%`,
                background: bps < 150 ? '#10b981' : bps < 400 ? '#f59e0b' : '#ef4444',
              }} />
            </div>
            <div className={styles.spreadScale}>
              <span>0</span><span>150 bps</span><span>400 bps</span><span>1000 bps</span>
            </div>
            <div className={styles.spreadClassification}>{currentResult.risk_classification}</div>
          </div>
          <div className={styles.bondMetrics}>
            <div className={styles.bondMetric}>
              <span>Risk-Free</span><strong>{currentResult.risk_free_yield_pct?.toFixed(2)}%</strong>
            </div>
            <div className={styles.bondMetric}>
              <span>Risky Yield</span><strong className={styles.down}>{currentResult.risky_yield_pct?.toFixed(2)}%</strong>
            </div>
            <div className={styles.bondMetric}>
              <span>Spread</span><strong>{currentResult.credit_spread_pct?.toFixed(4)}%</strong>
            </div>
          </div>
        </div>
      );
    }

    if (currentResult.short_interest_ratio_pct !== undefined) {
      const sir = currentResult.short_interest_ratio_pct;
      const gaugeColor = sir > 30 ? '#ef4444' : sir > 20 ? '#f59e0b' : '#10b981';
      return (
        <div className={styles.chartSection}>
          <div className={styles.chartHeader}>
            <h4>Short Interest Ratio</h4>
            <span className={styles.statusBadge} style={{ background: gaugeColor + '22', color: gaugeColor }}>
              {currentResult.squeeze_risk_label}
            </span>
          </div>
          <div className={styles.sirGauge}>
            <div className={styles.sirArc}>
              <svg viewBox="0 0 200 120" width="200" height="120">
                <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="#1e2538" strokeWidth="16" strokeLinecap="round" />
                <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke={gaugeColor} strokeWidth="16" strokeLinecap="round"
                  strokeDasharray={`${Math.min(sir / 100, 1) * 251.3} 251.3`} style={{ transition: 'stroke-dasharray 1s ease' }} />
                <text x="100" y="95" textAnchor="middle" fill="#fff" fontSize="28" fontWeight="700">{sir.toFixed(1)}%</text>
                <text x="100" y="112" textAnchor="middle" fill="#5a6a85" fontSize="11">of public float</text>
              </svg>
            </div>
          </div>
        </div>
      );
    }

    if (currentResult.real_rate_exact_pct !== undefined) {
      const data = [
        { name: 'Nominal Rate', value: currentResult.nominal_rate_pct, color: '#3b82f6' },
        { name: 'Inflation', value: currentResult.inflation_rate_pct, color: '#ef4444' },
        { name: 'Real Rate (Exact)', value: currentResult.real_rate_exact_pct, color: '#10b981' },
        { name: 'Real Rate (Approx)', value: currentResult.real_rate_approx_pct, color: '#8b5cf6' },
      ];
      return (
        <div className={styles.chartSection}>
          <h4>Fisher Equation Breakdown</h4>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={data} margin={{ top: 5, right: 10, bottom: 0, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2538" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: '#8e9cb0', fontSize: 10 }} axisLine={false} tickLine={false} />
              <YAxis tickFormatter={(v) => `${v}%`} tick={{ fill: '#5a6a85', fontSize: 11 }} axisLine={false} tickLine={false} width={40} />
              <Tooltip content={<CustomTooltip suffix="%" />} />
              <ReferenceLine y={0} stroke="#334155" />
              <Bar dataKey="value" radius={[6, 6, 0, 0]} name="Rate %">
                {data.map((entry, i) => <Cell key={i} fill={entry.color} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      );
    }

    if (currentResult.interest_earned_as_depositor !== undefined) {
      const data = [
        { name: 'Interest Earned', value: currentResult.interest_earned_as_depositor, color: '#10b981' },
        { name: 'Interest Paid', value: currentResult.interest_paid_as_borrower, color: '#ef4444' },
        { name: 'Bank Profit', value: currentResult.implied_bank_profit, color: '#8b5cf6' },
      ];
      return (
        <div className={styles.chartSection}>
          <h4>Savings vs Borrowing</h4>
          <ResponsiveContainer width="100%" height={160}>
            <BarChart data={data} margin={{ top: 5, right: 10, bottom: 0, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2538" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: '#8e9cb0', fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis tickFormatter={(v) => `$${v.toLocaleString()}`} tick={{ fill: '#5a6a85', fontSize: 11 }} axisLine={false} tickLine={false} width={60} />
              <Tooltip content={<CustomTooltip prefix="$" />} />
              <Bar dataKey="value" radius={[8, 8, 0, 0]} name="Amount">
                {data.map((entry, i) => <Cell key={i} fill={entry.color} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      );
    }

    return null;
  };

  // ─── Overview ─────────────────────────────────────────────────────────────────

  const cashFlowData = [
    { month: 'Aug', income: 6200, expenses: 4850 },
    { month: 'Sep', income: 6400, expenses: 4900 },
    { month: 'Oct', income: 6200, expenses: 5100 },
    { month: 'Nov', income: 6800, expenses: 4700 },
    { month: 'Dec', income: 7200, expenses: 5300 },
    { month: 'Jan', income: 6200, expenses: 4850 },
  ];

  const netWorthData = [
    { month: 'Aug', value: 178000 },
    { month: 'Sep', value: 183000 },
    { month: 'Oct', value: 180000 },
    { month: 'Nov', value: 191000 },
    { month: 'Dec', value: 195000 },
    { month: 'Jan', value: 200000 },
  ];

  const renderOverview = () => (
    <div className={styles.overviewGrid}>
      <div className={styles.statsRow}>
        {[
          { label: 'Net Worth', value: `$${(USER_FINANCIAL_DATA.netWorth / 1000).toFixed(0)}k`, sub: '+$5k this month', up: true },
          { label: 'Monthly Surplus', value: `+$${monthlySurplus.toLocaleString()}`, sub: `${savingsRate}% savings rate`, up: true },
          { label: 'Emergency Runway', value: `${liquidity.months.toFixed(1)} mo`, sub: 'Target: 6 months', up: liquidity.months >= 6 },
          { label: 'Total Debt', value: `$${(USER_FINANCIAL_DATA.totalDebt / 1000).toFixed(0)}k`, sub: 'Across all accounts', up: false },
        ].map((stat, i) => (
          <div key={i} className={styles.statCard}>
            <span className={styles.statLabel}>{stat.label}</span>
            <span className={`${styles.statValue} ${stat.up ? styles.positive : styles.negative}`}>{stat.value}</span>
            <span className={styles.statSub}>{stat.sub}</span>
          </div>
        ))}
      </div>

      <div className={styles.panel}>
        <div className={styles.panelHead}>
          <h2 className={styles.panelTitle}>Net Worth Trend</h2>
          <span className={styles.panelBadge}>6 months</span>
        </div>
        <div className={styles.chartPad}>
          <ResponsiveContainer width="100%" height={180}>
            <AreaChart data={netWorthData} margin={{ top: 5, right: 10, bottom: 0, left: 10 }}>
              <defs>
                <linearGradient id="nwGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#e8edf2" vertical={false} />
              <XAxis dataKey="month" tick={{ fill: '#7f8ea3', fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis tickFormatter={(v) => `$${(v/1000).toFixed(0)}k`} tick={{ fill: '#7f8ea3', fontSize: 11 }} axisLine={false} tickLine={false} width={50} />
              <Tooltip content={<CustomTooltip prefix="$" />} />
              <Area type="monotone" dataKey="value" stroke="#3b82f6" strokeWidth={2.5} fill="url(#nwGrad)" dot={false} name="Net Worth" />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className={styles.panel}>
        <div className={styles.panelHead}>
          <h2 className={styles.panelTitle}>Cash Flow</h2>
          <div className={styles.legendRow}>
            <span className={styles.dot} style={{ background: '#10b981' }} />Income
            <span className={styles.dot} style={{ background: '#ef4444' }} />Expenses
          </div>
        </div>
        <div className={styles.chartPad}>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={cashFlowData} barGap={4} margin={{ top: 5, right: 10, bottom: 0, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e8edf2" vertical={false} />
              <XAxis dataKey="month" tick={{ fill: '#7f8ea3', fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis tickFormatter={(v) => `$${(v/1000).toFixed(0)}k`} tick={{ fill: '#7f8ea3', fontSize: 11 }} axisLine={false} tickLine={false} width={50} />
              <Tooltip content={<CustomTooltip prefix="$" />} />
              <Bar dataKey="income" fill="#10b981" radius={[4, 4, 0, 0]} name="Income" />
              <Bar dataKey="expenses" fill="#ef4444" fillOpacity={0.75} radius={[4, 4, 0, 0]} name="Expenses" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className={styles.panel}>
        <div className={styles.panelHead}>
          <h2 className={styles.panelTitle}>Financial Health</h2>
          <span className={styles.panelBadge}>Snapshot</span>
        </div>
        <div className={styles.healthContent}>
          <div className={styles.healthRing}>
            <ScoreRing score={58} size={100} />
            <span className={styles.healthLabel}>Overall Score</span>
          </div>
          <div className={styles.healthBars}>
            {[
              { label: 'Debt Load', pct: 58, color: '#ea580c' },
              { label: 'Cash Buffer', pct: Math.round((liquidity.months / 6) * 100), color: '#f59e0b' },
              { label: 'Savings Rate', pct: savingsRate, color: '#10b981' },
              { label: 'Portfolio', pct: 70, color: '#3b82f6' },
            ].map((item, i) => (
              <div key={i} className={styles.healthItem}>
                <span className={styles.healthItemLabel}>{item.label}</span>
                <div className={styles.healthBar}>
                  <div className={styles.healthFill} style={{ width: `${item.pct}%`, background: item.color }} />
                </div>
                <span className={styles.healthPct}>{item.pct}%</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className={styles.panel}>
        <div className={styles.panelHead}>
          <h2 className={styles.panelTitle}>Allocation</h2>
          <span className={styles.panelBadge}>Breakdown</span>
        </div>
        <div className={styles.allocationLayout}>
          <ResponsiveContainer width={160} height={160}>
            <PieChart>
              <Pie data={PORTFOLIO_DATA} cx="50%" cy="50%" innerRadius={45} outerRadius={70}
                dataKey="value" strokeWidth={0}>
                {PORTFOLIO_DATA.map((entry, i) => <Cell key={i} fill={entry.color} />)}
              </Pie>
              <Tooltip formatter={(v: any) => `$${Number(v).toLocaleString()}`} />
            </PieChart>
          </ResponsiveContainer>
          <div className={styles.allocationLegend}>
            {PORTFOLIO_DATA.map((d, i) => (
              <div key={i} className={styles.allocItem}>
                <span className={styles.allocDot} style={{ background: d.color }} />
                <span className={styles.allocName}>{d.name}</span>
                <span className={styles.allocVal}>${(d.value / 1000).toFixed(0)}k</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className={styles.insightBanner}>
        <div className={styles.insightLeft}>
          <span className={styles.insightEyebrow}>⚠ Action Required</span>
          <h3>Cash buffer is below the safety threshold</h3>
          <p>With {liquidity.months.toFixed(1)} months of runway, you're exposed to unexpected shocks. Use the Financial Tools to model savings scenarios.</p>
        </div>
        <button className={styles.insightCta} onClick={() => handleNav('simulations')}>
          Open Financial Tools →
        </button>
      </div>
    </div>
  );

  // ─── Simulations Page ─────────────────────────────────────────────────────────

  const renderSimulations = () => (
    <div className={styles.simulationsPage}>
      <div className={styles.subMenuBar}>
        {SUB_MENUS.map((m) => (
          <button key={m.id}
            className={`${styles.subMenuItem} ${activeSubMenu === m.id ? styles.subMenuActive : ''}`}
            onClick={() => {
              setActiveSubMenu(m.id);
              setActiveCategory('all');
              const tools = FINANCIAL_MARKETS_TOOLS.filter(t =>
                SUB_MENU_CATEGORY_MAP[m.id]?.includes(t.category)
              );
              if (tools.length > 0) setSelectedTool(tools[0].id);
            }}>
            {m.label}
            {!m.active && <span className={styles.comingSoon}>soon</span>}
          </button>
        ))}
      </div>

      {(activeSubMenu === 'credit_risk_and_financing') ? (
        <div className={styles.toolsLayout}>
          <div className={styles.toolPicker}>
            <div className={styles.categoryFilter}>
              {categories.map(cat => (
                <button key={cat}
                  className={`${styles.catBtn} ${activeCategory === cat ? styles.catActive : ''}`}
                  onClick={() => setActiveCategory(cat)}>
                  {cat === 'all' ? 'All' : cat.split(' ')[0]}
                </button>
              ))}
            </div>
            <div className={styles.toolList}>
              {filteredTools.map(tool => (
                <button key={tool.id}
                  className={`${styles.toolListItem} ${selectedTool === tool.id ? styles.toolListActive : ''}`}
                  onClick={() => setSelectedTool(tool.id)}>
                  <span className={styles.toolIcon}>{tool.icon}</span>
                  <span className={styles.toolName}>{tool.name}</span>
                  <span className={styles.toolCategory}>{tool.category.split(' ')[0]}</span>
                </button>
              ))}
            </div>
          </div>

          <div className={styles.toolWorkspace}>
            <div className={styles.wsHeader}>
              <div>
                <h3 className={styles.wsTitle}>{selectedToolData?.name}</h3>
                <span className={styles.wsCat}>{selectedToolData?.category}</span>
              </div>
              <button className={styles.calcBtn} onClick={runCalculation} disabled={currentLoading}>
                {currentLoading ? <span className={styles.spinner} /> : '▶ Calculate'}
              </button>
            </div>

            <div className={styles.wsBody}>
              <div className={styles.wsInputs}>
                <h4 className={styles.wsSection}>Parameters</h4>
                <div className={styles.inputGrid}>
                  {renderInputFields()}
                </div>
              </div>

              {currentResult && (
                <div className={styles.wsResults}>
                  <h4 className={styles.wsSection}>Results</h4>
                  <div className={styles.explanationCard}>
                    <div className={styles.explanationIcon}>
                      {currentResult.success === false ? '❌' : '✅'}
                    </div>
                    <p>{currentResult.explanation}</p>
                  </div>
                  {renderCharts()}
                </div>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className={styles.placeholderPage}>
          <div className={styles.placeholderIcon}>⟁</div>
          <h3>{SUB_MENUS.find(m => m.id === activeSubMenu)?.label}</h3>
          <p>This module is under active development.</p>
        </div>
      )}
    </div>
  );

  // ─── My Financial Plan Page ───────────────────────────────────────────────────

  const renderMyPlan = () => {
    if (!user) return null;

    const sectionMap: Record<string, string> = {
      linked_accounts:    'plan_connections',
      assets_liabilities: 'plan_assets',
      property:           'plan_property',
      income:             'plan_income',
      spending:           'plan_expenses',
      cash_flows:         'plan_cashflow',
      wealth_transfer:    'plan_estate',
      return_assumptions: 'plan_rates',
    };

    const handleSectionNavigate = (sectionId: string) => {
      const subNavId = sectionMap[sectionId] ?? sectionId;
      setActivePlanSection(subNavId);
      setExpandedNav('my_plan');
      setActiveNav('my_plan');
    };

    return <PlanSummary onNavigateSection={handleSectionNavigate} />;
  };

  // ─── Render ───────────────────────────────────────────────────────────────────

  const renderMainContent = () => {
    switch (activeNav) {
      case 'simulations': return renderSimulations();
      case 'my_plan': return renderMyPlan();
      case 'portfolio': return (
        <div className={styles.placeholderPage}>
          <div className={styles.placeholderIcon}>◧</div>
          <h3>Portfolio Management</h3>
          <p>Track holdings, analyse performance, and rebalance your investment portfolio.</p>
          <button className={styles.placeholderButton}>Connect Portfolio</button>
        </div>
      );
      case 'reports': return (
        <div className={styles.placeholderPage}>
          <div className={styles.placeholderIcon}>⊟</div>
          <h3>Financial Reports</h3>
          <p>Downloadable risk assessments and scenario analysis coming soon.</p>
          <button className={styles.placeholderButton}>Generate Report</button>
        </div>
      );
      case 'profile': return (
        <div className={styles.placeholderPage}>
          <div className={styles.placeholderIcon}>◎</div>
          <h3>Your Profile</h3>
          <p>Manage your financial data and account preferences.</p>
          <button className={styles.placeholderButton}>Edit Profile</button>
        </div>
      );
      default: return renderOverview();
    }
  };

  const getPageTitle = () => {
    switch (activeNav) {
      case 'overview': return `Good day, ${firstName}.`;
      case 'simulations': return 'Financial Markets Toolkit';
      case 'my_plan': {
        const planSections = NAV.find(n => n.id === 'my_plan')?.subItems ?? [];
        const sec = planSections.find((s: any) => s.id === activePlanSection);
        return sec?.label ?? 'My Financial Plan';
      }
      case 'portfolio': return 'Portfolio Management';
      case 'reports': return 'Reports';
      case 'profile': return 'Profile';
      default: return `Good day, ${firstName}.`;
    }
  };

  const getPageSubtitle = () => {
    switch (activeNav) {
      case 'overview': return 'Your financial intelligence dashboard';
      case 'simulations': return 'Select a tool, configure parameters, and visualize results';
      case 'my_plan': return 'My Financial Plan  ·  Plan, project, and take control of your financial future';
      case 'portfolio': return 'Monitor and optimise your investment holdings';
      case 'reports': return 'Downloadable analysis';
      case 'profile': return 'Manage your account';
      default: return '';
    }
  };

  return (
    <div className={styles.page}>
      <aside className={styles.sidebar}>
        <div className={styles.sidebarTop}>
          <div className={styles.sidebarBrand}>
            <div className={styles.brandMark}>F</div>
            <span className={styles.brandName}>Fynnances</span>
          </div>
        </div>

        <nav className={styles.sidebarNav}>
          {NAV.map((item) => (
            <div key={item.id} className={styles.navGroup}>
              <button
                className={`${styles.navItem} ${activeNav === item.id ? styles.navActive : ''}`}
                onClick={() => handleNav(item.id)}>
                <span className={styles.navIcon}>{item.icon}</span>
                <span className={styles.navLabel}>{item.label}</span>
                {item.subItems && (
                  <span className={`${styles.navChevron} ${expandedNav === item.id ? styles.navChevronOpen : ''}`}>
                    ›
                  </span>
                )}
              </button>
              {item.subItems && expandedNav === item.id && (
                <div className={styles.subNavList}>
                  {item.subItems.map((sub: any) => (
                    <button
                      key={sub.id}
                      className={`${styles.subNavItem} ${activePlanSection === sub.id && activeNav === item.id ? styles.subNavActive : ''}`}
                      onClick={() => handleSubNav(item.id, sub.id)}>
                      {sub.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))}
        </nav>

        <div className={styles.sidebarBottom}>
          <div className={styles.trialLine}>Trial: <span>14 days left</span></div>
          <button className={styles.upgradeBtn}>Upgrade to Plus</button>
          <div className={styles.sidebarUser}>
            <div className={styles.avatar}>{initials}</div>
            <div className={styles.userInfo}>
              <span className={styles.userName}>{firstName}</span>
              <span className={styles.userPlan}>Free trial</span>
            </div>
            <button className={styles.logoutBtn} onClick={handleLogout} title="Sign out">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
                <path d="M9 21H5a2 2 0 01-2-2V5a2 2 0 012-2h4M16 17l5-5-5-5M21 12H9" />
              </svg>
            </button>
          </div>
        </div>
      </aside>

      <main className={styles.main}>
        <header className={styles.pageHeader}>
          <div>
            <h1 className={styles.pageTitle}>{getPageTitle()}</h1>
            <p className={styles.pageSubtitle}>{getPageSubtitle()}</p>
          </div>
        </header>
        <div className={styles.body}>{renderMainContent()}</div>
      </main>
    </div>
  );
}