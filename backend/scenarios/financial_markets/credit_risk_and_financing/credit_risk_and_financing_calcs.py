"""
financial_calcs.py  ──  Credit Risk & Financing Formula Engine
==============================================================
Covers ALL formulas from WQU Financial Markets M1, Lessons 1, 2 & 3.

Lesson 1 – Saving and Borrowing
    Simple/Compound interest, PV/FV, implied rate, continuous compounding,
    compounding frequency conversion, spot & forward rates,
    Fisher equation (exact + approx), retirement planning.

Lesson 2 – Counterparties and Credit Risk
    Default loss estimation, collateral coverage ratio,
    FDIC protection check, deposit insurance analysis,
    credit worthiness scoring (qualitative + quantitative),
    debt covenant check.

Lesson 3 – Buying and Selling Short
    Bond pricing (annual + semi-annual coupons, variable discount rates),
    Yield to Maturity (bisection solver),
    Zero-coupon bond yield, spot rate derivation,
    Credit spread, bid-ask spread,
    Short sale P&L (simple + compound financing),
    Short interest ratio + squeeze risk signal,
    Bond price-yield sensitivity schedule.

All functions are pure Python (no Django) for easy unit testing.
All monetary outputs are rounded to 2 d.p.; rates to 4-6 d.p.
Lay-friendly explanation strings are returned alongside every result.
"""

from __future__ import annotations
import math
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════
# ─── LESSON 1 ─── SAVING AND BORROWING ─────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

# ─── 1. Simple Interest ────────────────────────────────────────────────────

def simple_interest(principal: float, rate: float, years: float) -> dict:
    """
    simple interest = P × r × n
    Rate should be passed as a decimal (e.g. 0.05 for 5%).
    Returns interest earned, future value, and a plain-English explanation.
    """
    if principal <= 0:
        raise ValueError("Principal must be positive.")
    if rate < 0:
        raise ValueError("Rate cannot be negative.")
    if years <= 0:
        raise ValueError("Years must be positive.")

    interest = principal * rate * years
    future_value = principal + interest

    explanation = (
        f"You invest ${principal:,.2f} at a simple interest rate of {rate*100:.2f}% per year "
        f"for {years:.1f} year(s). Interest is only ever calculated on your original amount "
        f"(the principal), never on previous interest. "
        f"Total interest earned = ${interest:,.2f}. "
        f"You walk away with ${future_value:,.2f}."
    )
    return {
        "principal": round(principal, 2),
        "rate": round(rate, 6),
        "rate_pct": round(rate * 100, 4),
        "years": round(years, 4),
        "interest": round(interest, 2),
        "future_value": round(future_value, 2),
        "explanation": explanation,
    }


# ─── 2. Compound Interest ──────────────────────────────────────────────────

def compound_interest(principal: float, rate: float, years: float) -> dict:
    """
    compound interest = P × (1 + r)^t − P
    Interest earns interest – money grows exponentially.
    """
    if principal <= 0 or rate < 0 or years <= 0:
        raise ValueError("Principal and years must be positive; rate non-negative.")

    future_value = principal * (1 + rate) ** years
    interest = future_value - principal
    simple_fv = principal * (1 + rate * years)
    extra_vs_simple = future_value - simple_fv

    explanation = (
        f"You invest ${principal:,.2f} at a compound interest rate of {rate*100:.2f}% per year "
        f"for {years:.1f} year(s). Unlike simple interest, each year's interest is added to "
        f"your balance and the NEXT year's interest is calculated on that larger amount. "
        f"This 'interest on interest' effect gives you an extra ${extra_vs_simple:,.2f} "
        f"compared to simple interest. Total future value: ${future_value:,.2f}."
    )
    return {
        "principal": round(principal, 2),
        "rate": round(rate, 6),
        "rate_pct": round(rate * 100, 4),
        "years": round(years, 4),
        "interest": round(interest, 2),
        "future_value": round(future_value, 2),
        "extra_vs_simple": round(extra_vs_simple, 2),
        "explanation": explanation,
    }


# ─── 3. Present Value / Future Value ──────────────────────────────────────

def future_value_compound(pv: float, rate: float, years: float) -> dict:
    """FV = PV × (1 + r)^t"""
    if pv <= 0 or rate < 0 or years <= 0:
        raise ValueError("All inputs must be positive.")
    fv = pv * (1 + rate) ** years
    explanation = (
        f"${pv:,.2f} invested today at {rate*100:.2f}% per year will grow to "
        f"${fv:,.2f} in {years:.1f} year(s). This is the power of compounding – "
        f"your money multiplied by a factor of {fv/pv:.4f}x."
    )
    return {
        "present_value": round(pv, 2),
        "rate": round(rate, 6),
        "rate_pct": round(rate * 100, 4),
        "years": round(years, 4),
        "future_value": round(fv, 2),
        "growth_multiple": round(fv / pv, 6),
        "explanation": explanation,
    }


def present_value_compound(fv: float, rate: float, years: float) -> dict:
    """PV = FV / (1 + r)^t"""
    if fv <= 0 or rate < 0 or years <= 0:
        raise ValueError("All inputs must be positive.")
    pv = fv / (1 + rate) ** years
    discount_factor = 1 / (1 + rate) ** years
    explanation = (
        f"To have ${fv:,.2f} in {years:.1f} year(s), assuming {rate*100:.2f}% annual returns, "
        f"you need to invest ${pv:,.2f} TODAY. The discount factor is {discount_factor:.6f} – "
        f"meaning future money is worth less in today's terms. This is the core of the "
        f"'time value of money' concept."
    )
    return {
        "future_value": round(fv, 2),
        "rate": round(rate, 6),
        "rate_pct": round(rate * 100, 4),
        "years": round(years, 4),
        "present_value": round(pv, 2),
        "discount_factor": round(discount_factor, 6),
        "explanation": explanation,
    }


def implied_rate(pv: float, fv: float, years: float) -> dict:
    """r = (FV/PV)^(1/t) − 1"""
    if pv <= 0 or fv <= 0 or years <= 0:
        raise ValueError("Principal, future value, and years must all be positive.")
    rate = (fv / pv) ** (1 / years) - 1
    explanation = (
        f"You invested ${pv:,.2f} and received ${fv:,.2f} after {years:.1f} year(s). "
        f"The implied annual return (compounded) is {rate*100:.4f}%. "
        f"Think of this as: 'what % per year did my money actually grow at?'"
    )
    return {
        "present_value": round(pv, 2),
        "future_value": round(fv, 2),
        "years": round(years, 4),
        "implied_rate": round(rate, 6),
        "implied_rate_pct": round(rate * 100, 4),
        "explanation": explanation,
    }


# ─── 4. Continuous Compounding ─────────────────────────────────────────────

def continuous_compounding(pv: float, rate: float, years: float) -> dict:
    """FV = PV × e^(r × t) — compounding at infinite frequency."""
    if pv <= 0 or rate < 0 or years <= 0:
        raise ValueError("All inputs must be positive.")
    fv = pv * math.exp(rate * years)
    fv_annual = pv * (1 + rate) ** years
    extra = fv - fv_annual
    explanation = (
        f"Continuous compounding means interest is being added every single instant "
        f"(infinitely often), not just yearly or monthly. "
        f"${pv:,.2f} at {rate*100:.2f}% for {years:.1f} year(s) grows to ${fv:,.2f}, "
        f"which is ${extra:,.2f} MORE than annual compounding (${fv_annual:,.2f}). "
        f"Used heavily in academic finance and derivatives pricing."
    )
    return {
        "present_value": round(pv, 2),
        "rate": round(rate, 6),
        "rate_pct": round(rate * 100, 4),
        "years": round(years, 4),
        "future_value": round(fv, 2),
        "future_value_annual_for_comparison": round(fv_annual, 2),
        "extra_vs_annual": round(extra, 2),
        "explanation": explanation,
    }


def time_to_double_continuous(rate: float) -> dict:
    """t = ln(2) / r  – Rule of 69.3 for continuous compounding."""
    if rate <= 0:
        raise ValueError("Rate must be positive.")
    t = math.log(2) / rate
    rule_of_72 = 72 / (rate * 100)
    explanation = (
        f"At a continuously compounded rate of {rate*100:.2f}% per year, "
        f"your investment doubles in {t:.2f} years. "
        f"For comparison, the popular 'Rule of 72' (divide 72 by the rate %) gives {rule_of_72:.2f} years – "
        f"a quick mental approximation. The exact continuous formula uses ln(2) ≈ 0.6931."
    )
    return {
        "rate": round(rate, 6),
        "rate_pct": round(rate * 100, 4),
        "years_to_double": round(t, 4),
        "rule_of_72_approx": round(rule_of_72, 4),
        "explanation": explanation,
    }


# ─── 5. Compounding Frequency Conversion ──────────────────────────────────

def convert_compounding_frequency(r_m: float, m: int, q: int) -> dict:
    """
    Convert nominal rate r_m compounded m times/year
    to equivalent nominal rate compounded q times/year.
    r_q = q × [(1 + r_m/m)^(m/q) − 1]
    """
    if m <= 0 or q <= 0:
        raise ValueError("Compounding frequencies must be positive integers.")
    r_q = q * ((1 + r_m / m) ** (m / q) - 1)
    ear = (1 + r_m / m) ** m - 1  # Effective Annual Rate

    freq_names = {1: "annually", 2: "semi-annually", 4: "quarterly",
                  12: "monthly", 52: "weekly", 365: "daily"}
    from_name = freq_names.get(m, f"{m}x/year")
    to_name = freq_names.get(q, f"{q}x/year")

    explanation = (
        f"A nominal rate of {r_m*100:.4f}% compounded {from_name} ({m}x/year) "
        f"is EQUIVALENT to {r_q*100:.4f}% compounded {to_name} ({q}x/year). "
        f"Both produce the same effective annual return of {ear*100:.4f}%. "
        f"This matters when comparing products with different compounding schedules – "
        f"a monthly-compounded rate and a quarterly-compounded rate can look similar "
        f"on the surface but be very different in practice."
    )
    return {
        "nominal_rate_input": round(r_m, 6),
        "nominal_rate_input_pct": round(r_m * 100, 4),
        "freq_input": m,
        "freq_target": q,
        "nominal_rate_converted": round(r_q, 6),
        "nominal_rate_converted_pct": round(r_q * 100, 4),
        "effective_annual_rate": round(ear, 6),
        "effective_annual_rate_pct": round(ear * 100, 4),
        "explanation": explanation,
    }


# ─── 6. Spot & Forward Rates ───────────────────────────────────────────────

def forward_rate(spot_t: float, t: int, spot_s: float, s: int) -> dict:
    """
    f(0, s, t−s) = [(1 + r(0,t))^t / (1 + r(0,s))^s]^[1/(t−s)] − 1
    Returns the implied forward rate starting at s, lasting (t−s) years.
    """
    if s >= t:
        raise ValueError("s must be less than t (near maturity must be shorter than far maturity).")
    tenor = t - s
    fwd = ((1 + spot_t) ** t / (1 + spot_s) ** s) ** (1 / tenor) - 1
    explanation = (
        f"You know the {s}-year spot rate is {spot_s*100:.4f}% and the {t}-year spot rate "
        f"is {spot_t*100:.4f}%. The IMPLIED forward rate – the rate the market expects "
        f"for a {tenor}-year investment starting in year {s} – is {fwd*100:.4f}%. "
        f"This is derived purely from today's yield curve, no guesswork needed. "
        f"If you locked in a {t}-year investment vs chaining a {s}-year + forward, "
        f"these should give the same result (no-arbitrage principle)."
    )
    return {
        "spot_rate_s": round(spot_s, 6),
        "spot_rate_s_pct": round(spot_s * 100, 4),
        "maturity_s": s,
        "spot_rate_t": round(spot_t, 6),
        "spot_rate_t_pct": round(spot_t * 100, 4),
        "maturity_t": t,
        "forward_tenor_years": tenor,
        "forward_rate": round(fwd, 6),
        "forward_rate_pct": round(fwd * 100, 4),
        "explanation": explanation,
    }


# ─── 7. Fisher Equation ───────────────────────────────────────────────────

def fisher_equation(nominal_rate: float, inflation_rate: float) -> dict:
    """
    Exact:  r_r = (1 + r_n) / (1 + π^e) − 1
    Approx: r_r ≈ r_n − π^e
    """
    real_exact = (1 + nominal_rate) / (1 + inflation_rate) - 1
    real_approx = nominal_rate - inflation_rate
    diff = abs(real_exact - real_approx)

    if real_exact > 0:
        sentiment = "Your money is GROWING in real terms – you're beating inflation. ✅"
    elif real_exact == 0:
        sentiment = "You're breaking even with inflation – your purchasing power is flat."
    else:
        sentiment = (
            "⚠️ Your real return is NEGATIVE – inflation is eating your purchasing power faster "
            "than your interest is growing it. You'd be better off spending now."
        )

    explanation = (
        f"Nominal rate = {nominal_rate*100:.2f}% (what the bank advertises). "
        f"Inflation = {inflation_rate*100:.2f}% (how fast prices are rising). "
        f"Real rate (exact Fisher) = {real_exact*100:.4f}%. "
        f"Real rate (approximate) = {real_approx*100:.4f}%. "
        f"The difference between exact and approximate is {diff*100:.6f}% – negligible at low rates. "
        f"{sentiment}"
    )
    return {
        "nominal_rate": round(nominal_rate, 6),
        "nominal_rate_pct": round(nominal_rate * 100, 4),
        "inflation_rate": round(inflation_rate, 6),
        "inflation_rate_pct": round(inflation_rate * 100, 4),
        "real_rate_exact": round(real_exact, 6),
        "real_rate_exact_pct": round(real_exact * 100, 4),
        "real_rate_approx": round(real_approx, 6),
        "real_rate_approx_pct": round(real_approx * 100, 4),
        "purchasing_power_sentiment": sentiment,
        "explanation": explanation,
    }


# ─── 8. Retirement Savings ────────────────────────────────────────────────

def retirement_annual_contribution(
    target_pv: float,
    discount_rate: float,
    investment_return: float,
    years_to_retire: int,
) -> dict:
    """
    How much must be deposited annually (end of year) to reach
    `target_pv` (in today's money) after `years_to_retire` years?

    Step 1: FV_target = target_pv × (1 + discount_rate)^n
    Step 2: Solve annuity equation for H (annual contribution).
    """
    n = years_to_retire
    r = investment_return

    fv_target = target_pv * (1 + discount_rate) ** n
    annuity_factor = (1 + r) * ((1 + r) ** n - 1) / r
    H = fv_target / annuity_factor

    total_contributed = H * n
    investment_growth = fv_target - total_contributed
    pct_from_growth = (investment_growth / fv_target) * 100

    explanation = (
        f"Goal: retire with ${target_pv:,.2f} in TODAY'S money in {n} years. "
        f"Accounting for {discount_rate*100:.2f}% inflation/discounting, you actually need "
        f"${fv_target:,.2f} in future money. "
        f"Investing at {r*100:.2f}% per year, you must contribute "
        f"${H:,.2f} EVERY YEAR (end of year). "
        f"Total you'll physically deposit: ${total_contributed:,.2f}. "
        f"Investment returns will add ${investment_growth:,.2f} ({pct_from_growth:.1f}% of your goal) – "
        f"meaning the market does a large chunk of the heavy lifting for you!"
    )
    return {
        "target_today": round(target_pv, 2),
        "discount_rate": round(discount_rate, 6),
        "discount_rate_pct": round(discount_rate * 100, 4),
        "investment_return": round(investment_return, 6),
        "investment_return_pct": round(investment_return * 100, 4),
        "years": n,
        "future_value_needed": round(fv_target, 2),
        "annual_contribution": round(H, 2),
        "total_contributed": round(total_contributed, 2),
        "investment_growth_contribution": round(investment_growth, 2),
        "pct_from_market_returns": round(pct_from_growth, 2),
        "annuity_factor": round(annuity_factor, 6),
        "explanation": explanation,
    }


# ─── 9. Savings vs Borrowing Rate Analysis ────────────────────────────────

def savings_vs_borrowing(
    amount: float,
    savings_rate: float,
    borrowing_rate: float,
    years: float,
) -> dict:
    """
    Compares what you earn as a depositor vs what you pay as a borrower
    on the same amount, over the same period.
    """
    interest_earned = amount * savings_rate * years          # simple (as per lesson)
    interest_paid = amount * borrowing_rate * years          # simple
    bank_profit = interest_paid - interest_earned
    spread = borrowing_rate - savings_rate

    explanation = (
        f"On ${amount:,.2f} over {years:.1f} year(s): "
        f"As a DEPOSITOR you earn ${interest_earned:,.2f} (at {savings_rate*100:.2f}%). "
        f"As a BORROWER you pay ${interest_paid:,.2f} (at {borrowing_rate*100:.2f}%). "
        f"The bank's spread is {spread*100:.2f}% — they pocket ${bank_profit:,.2f} as profit. "
        f"This is why banks exist: borrow cheap from depositors, lend expensive to borrowers."
    )
    return {
        "amount": round(amount, 2),
        "savings_rate_pct": round(savings_rate * 100, 4),
        "borrowing_rate_pct": round(borrowing_rate * 100, 4),
        "years": round(years, 4),
        "interest_earned_as_depositor": round(interest_earned, 2),
        "interest_paid_as_borrower": round(interest_paid, 2),
        "bank_spread_pct": round(spread * 100, 4),
        "implied_bank_profit": round(bank_profit, 2),
        "explanation": explanation,
    }


# ─── 10. Growth Schedule (Year-by-Year Chart Data) ────────────────────────

def growth_schedule(
    principal: float,
    rate: float,
    years: int,
    mode: str = "compound",
) -> list[dict]:
    """
    Returns year-by-year balance for chart rendering.
    mode: 'simple' | 'compound' | 'continuous'
    """
    schedule = []
    for t in range(years + 1):
        if mode == "simple":
            value = principal * (1 + rate * t)
        elif mode == "continuous":
            value = principal * math.exp(rate * t)
        else:
            value = principal * (1 + rate) ** t
        gain = value - principal
        schedule.append({
            "year": t,
            "value": round(value, 2),
            "gain": round(gain, 2),
            "gain_pct": round((gain / principal) * 100, 4) if principal > 0 else 0,
        })
    return schedule


# ═══════════════════════════════════════════════════════════════════════════
# ─── LESSON 2 ─── COUNTERPARTIES AND CREDIT RISK ───────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

# ─── 11. Default Loss Estimator ───────────────────────────────────────────

def default_loss_estimator(
    principal: float,
    recovery_rate: float,          # e.g. 0.40 = 40 cents on the dollar
    fdic_insured: bool = False,
    fdic_limit: float = 250_000.0,
) -> dict:
    """
    Estimates loss given default (LGD) based on recovery rate.
    Applies FDIC-style deposit insurance if applicable.
    Based on Lesson 2 §3 & §4 example.
    """
    if not (0 <= recovery_rate <= 1):
        raise ValueError("Recovery rate must be between 0 and 1.")

    amount_recovered_without_insurance = principal * recovery_rate
    amount_lost_without_insurance = principal - amount_recovered_without_insurance

    if fdic_insured:
        protected_amount = min(principal, fdic_limit)
        unprotected_amount = max(0.0, principal - fdic_limit)
        amount_recovered_with_insurance = protected_amount + (unprotected_amount * recovery_rate)
        amount_lost_with_insurance = principal - amount_recovered_with_insurance
    else:
        protected_amount = 0.0
        amount_recovered_with_insurance = amount_recovered_without_insurance
        amount_lost_with_insurance = amount_lost_without_insurance

    lgd_pct = (amount_lost_without_insurance / principal) * 100 if principal > 0 else 0

    if fdic_insured:
        explanation = (
            f"Your ${principal:,.2f} deposit is in an FDIC-insured account. "
            f"Even if the bank fails, the government protects up to ${fdic_limit:,.2f}. "
            f"Protected: ${protected_amount:,.2f}. Unprotected overage: ${unprotected_amount:,.2f}. "
            f"With insurance, you recover ${amount_recovered_with_insurance:,.2f} "
            f"(lose only ${amount_lost_with_insurance:,.2f}). "
            f"WITHOUT insurance, at a {recovery_rate*100:.0f}% recovery rate you'd get back only "
            f"${amount_recovered_without_insurance:,.2f}, losing ${amount_lost_without_insurance:,.2f}."
        )
    else:
        explanation = (
            f"Your ${principal:,.2f} is NOT insured. The bank defaulted and will pay "
            f"{recovery_rate*100:.0f} cents per dollar. "
            f"You recover ${amount_recovered_without_insurance:,.2f} and LOSE "
            f"${amount_lost_without_insurance:,.2f} ({lgd_pct:.1f}% of your money). "
            f"This illustrates why deposit insurance (FDIC/KDIC/IADI) exists – "
            f"to prevent ordinary people losing savings to bank failures."
        )
    return {
        "principal": round(principal, 2),
        "recovery_rate_pct": round(recovery_rate * 100, 2),
        "fdic_insured": fdic_insured,
        "fdic_limit": fdic_limit,
        "protected_amount": round(protected_amount, 2),
        "recovered_without_insurance": round(amount_recovered_without_insurance, 2),
        "lost_without_insurance": round(amount_lost_without_insurance, 2),
        "recovered_with_insurance": round(amount_recovered_with_insurance, 2),
        "lost_with_insurance": round(amount_lost_with_insurance, 2),
        "loss_given_default_pct": round(lgd_pct, 4),
        "explanation": explanation,
    }


# ─── 12. Collateral Coverage Ratio ────────────────────────────────────────

def collateral_coverage(
    loan_amount: float,
    collateral_value: float,
    collateral_type: str = "physical",   # 'physical' | 'financial'
) -> dict:
    """
    Assesses whether collateral adequately covers a loan.
    A ratio ≥ 1 means the collateral is worth at least the loan.
    Based on Lesson 2 §4.
    """
    if loan_amount <= 0 or collateral_value < 0:
        raise ValueError("Loan amount must be positive; collateral value non-negative.")

    ratio = collateral_value / loan_amount
    shortfall = max(0.0, loan_amount - collateral_value)
    surplus = max(0.0, collateral_value - loan_amount)

    if ratio >= 1.5:
        risk_level = "LOW"
        risk_description = "Collateral is comfortably above the loan. Lender well-protected."
    elif ratio >= 1.0:
        risk_level = "MODERATE"
        risk_description = "Collateral covers the loan but with little buffer."
    elif ratio >= 0.5:
        risk_level = "HIGH"
        risk_description = "Significant undercollateralisation. Lender at notable risk."
    else:
        risk_level = "VERY HIGH"
        risk_description = "Severely undercollateralised. Lender likely to incur large losses on default."

    explanation = (
        f"Loan: ${loan_amount:,.2f}. Collateral ({collateral_type}): ${collateral_value:,.2f}. "
        f"Coverage ratio = {ratio:.4f}x. "
        f"{'Surplus: $' + f'{surplus:,.2f}' if surplus > 0 else 'Shortfall: $' + f'{shortfall:,.2f}'}. "
        f"Risk level: {risk_level}. {risk_description} "
        f"Collateral is the asset the lender can seize if you default – like a car for a car loan, "
        f"or your house for a mortgage."
    )
    return {
        "loan_amount": round(loan_amount, 2),
        "collateral_value": round(collateral_value, 2),
        "collateral_type": collateral_type,
        "coverage_ratio": round(ratio, 4),
        "shortfall": round(shortfall, 2),
        "surplus": round(surplus, 2),
        "risk_level": risk_level,
        "risk_description": risk_description,
        "explanation": explanation,
    }


# ─── 13. Credit Worthiness Scorer ─────────────────────────────────────────

def creditworthiness_score(
    payment_history_score: int,   # 0-100: 100 = perfect history
    debt_to_income_ratio: float,  # e.g. 0.35 = 35% of income goes to debt
    loan_amount: float,
    annual_income: float,
    years_employed: float,
    has_collateral: bool,
) -> dict:
    """
    Qualitative-quantitative credit assessment.
    Returns a score 0-100, a risk tier, and an estimated interest premium.
    Based on Lesson 2 §3 concepts (creditworthiness, default risk).
    """
    score = 0.0

    # Payment history (40% weight)
    score += payment_history_score * 0.40

    # Debt-to-income (25% weight) – lower is better
    dti_score = max(0, 100 - (debt_to_income_ratio * 200))
    score += dti_score * 0.25

    # Loan-to-income ratio (20% weight)
    lti = loan_amount / max(annual_income, 1)
    lti_score = max(0, 100 - (lti * 20))
    score += lti_score * 0.20

    # Employment stability (10% weight)
    emp_score = min(100, years_employed * 10)
    score += emp_score * 0.10

    # Collateral bonus (5% weight)
    score += 5 if has_collateral else 0

    score = min(100, max(0, score))

    if score >= 80:
        tier, premium = "PRIME", 0.5
    elif score >= 65:
        tier, premium = "NEAR-PRIME", 1.5
    elif score >= 50:
        tier, premium = "SUB-PRIME", 4.0
    else:
        tier, premium = "HIGH-RISK", 8.0

    explanation = (
        f"Credit Score: {score:.1f}/100. Tier: {tier}. "
        f"This score considers: payment history ({payment_history_score}/100), "
        f"debt-to-income ({debt_to_income_ratio*100:.1f}%), "
        f"loan-to-income ({(loan_amount/annual_income):.2f}x), "
        f"employment ({years_employed:.1f} yrs), collateral ({'yes' if has_collateral else 'no'}). "
        f"Expected interest rate PREMIUM above risk-free rate: +{premium:.2f}%. "
        f"Banks charge more to riskier borrowers to compensate for the higher probability "
        f"they won't be repaid – this is credit risk in action."
    )
    return {
        "credit_score": round(score, 2),
        "tier": tier,
        "interest_rate_premium_pct": premium,
        "payment_history_score": payment_history_score,
        "debt_to_income_ratio_pct": round(debt_to_income_ratio * 100, 2),
        "loan_to_income_ratio": round(loan_amount / max(annual_income, 1), 4),
        "years_employed": years_employed,
        "has_collateral": has_collateral,
        "explanation": explanation,
    }


# ─── 14. Debt Covenant Breach Checker ────────────────────────────────────

def debt_covenant_check(
    current_ratio: float,        # current assets / current liabilities (≥ threshold)
    debt_equity_ratio: float,    # total debt / equity (≤ threshold)
    interest_coverage: float,    # EBIT / interest expense (≥ threshold)
    covenant_current_min: float = 1.5,
    covenant_de_max: float = 3.0,
    covenant_ic_min: float = 2.0,
) -> dict:
    """
    Checks whether a company is in breach of typical financial covenants.
    Covenant breach can trigger cross-default on all loans → bankruptcy risk.
    Based on Lesson 2 §2 (financial covenants).
    """
    breaches = []
    warnings = []

    cr_ok = current_ratio >= covenant_current_min
    if not cr_ok:
        breaches.append(f"Current Ratio {current_ratio:.2f} < minimum {covenant_current_min:.2f}")
    elif current_ratio < covenant_current_min * 1.1:
        warnings.append(f"Current Ratio {current_ratio:.2f} is close to minimum {covenant_current_min:.2f}")

    de_ok = debt_equity_ratio <= covenant_de_max
    if not de_ok:
        breaches.append(f"Debt/Equity {debt_equity_ratio:.2f} > maximum {covenant_de_max:.2f}")
    elif debt_equity_ratio > covenant_de_max * 0.9:
        warnings.append(f"D/E {debt_equity_ratio:.2f} is approaching maximum {covenant_de_max:.2f}")

    ic_ok = interest_coverage >= covenant_ic_min
    if not ic_ok:
        breaches.append(f"Interest Coverage {interest_coverage:.2f}x < minimum {covenant_ic_min:.2f}x")
    elif interest_coverage < covenant_ic_min * 1.2:
        warnings.append(f"Interest Coverage {interest_coverage:.2f}x is close to minimum {covenant_ic_min:.2f}x")

    in_breach = len(breaches) > 0
    status = "BREACH" if in_breach else ("WARNING" if warnings else "COMPLIANT")

    explanation = (
        f"Covenant Status: {status}. "
        f"Current Ratio: {current_ratio:.2f} ({'✅' if cr_ok else '❌'} min {covenant_current_min:.2f}). "
        f"D/E Ratio: {debt_equity_ratio:.2f} ({'✅' if de_ok else '❌'} max {covenant_de_max:.2f}). "
        f"Interest Coverage: {interest_coverage:.2f}x ({'✅' if ic_ok else '❌'} min {covenant_ic_min:.2f}x). "
        + (f"BREACHES: {'; '.join(breaches)}. " if breaches else "") +
        f"Debt covenants are rules lenders embed in loan agreements. "
        f"Breaching even ONE can trigger immediate repayment of ALL loans simultaneously, "
        f"which often causes bankruptcy if the company lacks liquidity."
    )
    return {
        "current_ratio": round(current_ratio, 4),
        "debt_equity_ratio": round(debt_equity_ratio, 4),
        "interest_coverage": round(interest_coverage, 4),
        "covenant_current_min": covenant_current_min,
        "covenant_de_max": covenant_de_max,
        "covenant_ic_min": covenant_ic_min,
        "status": status,
        "breaches": breaches,
        "warnings": warnings,
        "in_breach": in_breach,
        "explanation": explanation,
    }


# ═══════════════════════════════════════════════════════════════════════════
# ─── LESSON 3 ─── BUYING AND SELLING SHORT ──────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

# ─── 15. Bond Price – Annual Coupons ─────────────────────────────────────

def bond_price_annual(
    face_value: float,
    coupon_rate: float,
    years: int,
    discount_rate: float,
) -> dict:
    """
    Price a bond with annual coupon payments via DCF.
    P = Σ [C / (1+r)^t] + F / (1+r)^n
    """
    if years <= 0:
        raise ValueError("years must be a positive integer.")
    coupon = face_value * coupon_rate
    cash_flows = []
    price = 0.0
    for t in range(1, years + 1):
        cf = coupon if t < years else coupon + face_value
        pv_cf = cf / (1 + discount_rate) ** t
        price += pv_cf
        cash_flows.append({
            "year": t,
            "cash_flow": round(cf, 2),
            "discount_factor": round(1 / (1 + discount_rate) ** t, 6),
            "present_value": round(pv_cf, 2),
        })

    if price > face_value * 1.0001:
        par_status = "above_par"
        par_label = "ABOVE PAR (PREMIUM)"
        par_reason = (
            f"The bond's coupon ({coupon_rate*100:.2f}%) is HIGHER than the market rate "
            f"({discount_rate*100:.2f}%), so investors pay a premium to own it."
        )
    elif price < face_value * 0.9999:
        par_status = "below_par"
        par_label = "BELOW PAR (DISCOUNT)"
        par_reason = (
            f"The bond's coupon ({coupon_rate*100:.2f}%) is LOWER than the market rate "
            f"({discount_rate*100:.2f}%), so you'd only buy it at a discount."
        )
    else:
        par_status = "at_par"
        par_label = "AT PAR"
        par_reason = "The coupon rate equals the market rate."

    explanation = (
        f"Bond face value: ${face_value:,.2f}. Coupon: {coupon_rate*100:.2f}% = ${coupon:,.2f}/year. "
        f"Years to maturity: {years}. Market (discount) rate: {discount_rate*100:.2f}%. "
        f"Bond price (fair value TODAY): ${price:,.2f}. Status: {par_label}. {par_reason} "
        f"Bond pricing is just adding up the present value of every future cash flow."
    )
    return {
        "face_value": round(face_value, 2),
        "coupon_rate": round(coupon_rate, 6),
        "coupon_rate_pct": round(coupon_rate * 100, 4),
        "annual_coupon": round(coupon, 2),
        "years": years,
        "discount_rate": round(discount_rate, 6),
        "discount_rate_pct": round(discount_rate * 100, 4),
        "bond_price": round(price, 2),
        "par_status": par_status,
        "par_label": par_label,
        "cash_flows": cash_flows,
        "explanation": explanation,
    }


# ─── 16. Bond Price – Semi-Annual Coupons ────────────────────────────────

def bond_price_semiannual(
    face_value: float,
    coupon_rate: float,
    years: int,
    discount_rate: float,
) -> dict:
    """
    Price a bond with semi-annual coupon payments (standard U.S. convention).
    P = Σ_{j=1}^{2n} [M × c/2 / (1 + x/2)^j] + M / (1 + x/2)^{2n}
    """
    if years <= 0:
        raise ValueError("years must be a positive integer.")
    n_periods = 2 * years
    semi_coupon = face_value * coupon_rate / 2
    semi_rate = discount_rate / 2
    cash_flows = []
    price = 0.0
    for j in range(1, n_periods + 1):
        cf = semi_coupon if j < n_periods else semi_coupon + face_value
        pv_cf = cf / (1 + semi_rate) ** j
        price += pv_cf
        cash_flows.append({
            "period": j,
            "period_years": round(j / 2, 2),
            "cash_flow": round(cf, 2),
            "discount_factor": round(1 / (1 + semi_rate) ** j, 6),
            "present_value": round(pv_cf, 2),
        })

    if price > face_value * 1.0001:
        par_status = "above_par"
    elif price < face_value * 0.9999:
        par_status = "below_par"
    else:
        par_status = "at_par"

    explanation = (
        f"Semi-annual bond: ${face_value:,.2f} face, {coupon_rate*100:.2f}% annual coupon "
        f"= ${semi_coupon:,.2f} paid every 6 months. {years}-year maturity. "
        f"Market rate: {discount_rate*100:.2f}% p.a. ({semi_rate*100:.4f}% per period). "
        f"Fair price: ${price:,.2f} ({par_status.replace('_',' ')}). "
        f"Semi-annual pricing uses 2n periods with halved coupon and halved rate – "
        f"this is standard in the U.S. Treasury market."
    )
    return {
        "face_value": round(face_value, 2),
        "coupon_rate": round(coupon_rate, 6),
        "coupon_rate_pct": round(coupon_rate * 100, 4),
        "semi_annual_coupon": round(semi_coupon, 2),
        "years": years,
        "periods": n_periods,
        "discount_rate": round(discount_rate, 6),
        "discount_rate_pct": round(discount_rate * 100, 4),
        "bond_price": round(price, 2),
        "par_status": par_status,
        "cash_flows": cash_flows,
        "explanation": explanation,
    }


# ─── 17. Yield to Maturity (Bisection Solver) ────────────────────────────

def yield_to_maturity(
    market_price: float,
    face_value: float,
    coupon_rate: float,
    years: int,
    frequency: int = 1,
    tol: float = 1e-8,
    max_iter: int = 1000,
) -> dict:
    """
    Solve for the YTM (x) that equates discounted cash flows to market price.
    Annual: P = Σ C/(1+x)^t + F/(1+x)^n
    Semi-annual: P = Σ (C/2)/(1+x/2)^j + F/(1+x/2)^{2n}
    """
    if market_price <= 0 or face_value <= 0 or years <= 0:
        raise ValueError("market_price, face_value, and years must be positive.")

    def _price(ytm: float) -> float:
        p = 0.0
        n_periods = years * frequency
        period_rate = ytm / frequency
        period_coupon = face_value * coupon_rate / frequency
        for j in range(1, n_periods + 1):
            cf = period_coupon if j < n_periods else period_coupon + face_value
            p += cf / (1 + period_rate) ** j
        return p

    lo, hi = 0.000001, 1.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        p_mid = _price(mid)
        if abs(p_mid - market_price) < tol:
            break
        if p_mid > market_price:
            lo = mid
        else:
            hi = mid

    ytm = (lo + hi) / 2.0
    coupon_pct = coupon_rate * 100

    if market_price < face_value:
        ytm_interpretation = (
            f"Bond is trading BELOW par (discount). YTM ({ytm*100:.4f}%) > coupon rate ({coupon_pct:.2f}%). "
            f"You get extra return from the price appreciation to face value at maturity."
        )
    elif market_price > face_value:
        ytm_interpretation = (
            f"Bond is trading ABOVE par (premium). YTM ({ytm*100:.4f}%) < coupon rate ({coupon_pct:.2f}%). "
            f"You lose some return because you paid more than face value."
        )
    else:
        ytm_interpretation = f"Bond at par. YTM equals the coupon rate ({coupon_pct:.2f}%)."

    explanation = (
        f"You paid ${market_price:,.2f} for a bond with ${face_value:,.2f} face, "
        f"{coupon_pct:.2f}% coupon, {years} years to maturity, {frequency}x/year payments. "
        f"Implied YTM: {ytm*100:.4f}% per year. {ytm_interpretation} "
        f"YTM is the single discount rate that makes the bond's present value equal its price – "
        f"it's the all-in return you'd earn if you held the bond to maturity."
    )
    return {
        "market_price": round(market_price, 2),
        "face_value": round(face_value, 2),
        "coupon_rate": round(coupon_rate, 6),
        "coupon_rate_pct": round(coupon_rate * 100, 4),
        "years": years,
        "frequency": frequency,
        "ytm": round(ytm, 6),
        "ytm_pct": round(ytm * 100, 4),
        "price_check": round(_price(ytm), 2),
        "explanation": explanation,
    }


# ─── 18. Zero-Coupon Bond Yield ───────────────────────────────────────────

def zero_coupon_bond_yield(
    face_value: float,
    market_price: float,
    years: int,
) -> dict:
    """
    yield = (F/P)^(1/n) − 1
    The implied spot rate r(0, n).
    """
    if market_price <= 0 or face_value <= 0 or years <= 0:
        raise ValueError("All inputs must be positive.")
    ytm = (face_value / market_price) ** (1 / years) - 1
    discount_pct = ((face_value - market_price) / face_value) * 100

    explanation = (
        f"Zero-coupon bond: buy for ${market_price:,.2f}, receive ${face_value:,.2f} in {years} years, "
        f"NO interest payments in between. That's a {discount_pct:.2f}% discount to face value. "
        f"Implied annual yield: {ytm*100:.4f}%. This also gives you the spot rate r(0,{years}) "
        f"which is used to build the zero-coupon yield curve – a fundamental tool in bond pricing "
        f"and derivatives."
    )
    return {
        "face_value": round(face_value, 2),
        "market_price": round(market_price, 2),
        "years": years,
        "zero_coupon_yield": round(ytm, 6),
        "zero_coupon_yield_pct": round(ytm * 100, 4),
        "discount_to_face_pct": round(discount_pct, 4),
        "spot_rate_label": f"r(0,{years})",
        "explanation": explanation,
    }


# ─── 19. Credit Spread ────────────────────────────────────────────────────

def credit_spread(risky_yield: float, risk_free_yield: float) -> dict:
    """
    Credit spread = risky bond yield − risk-free (government) bond yield.
    Compensation for default probability.
    """
    spread = risky_yield - risk_free_yield
    spread_bps = spread * 10_000

    if spread_bps < 0:
        raise ValueError("Risky bond yield should be higher than risk-free yield.")

    if spread_bps < 50:
        risk_label = "INVESTMENT GRADE (very low default risk)"
    elif spread_bps < 150:
        risk_label = "INVESTMENT GRADE (moderate)"
    elif spread_bps < 400:
        risk_label = "HIGH YIELD / 'Junk' (elevated default risk)"
    else:
        risk_label = "DISTRESSED (very high default risk)"

    explanation = (
        f"Government (risk-free) bond yield: {risk_free_yield*100:.4f}%. "
        f"Corporate/risky bond yield: {risky_yield*100:.4f}%. "
        f"Credit spread: {spread*100:.4f}% = {spread_bps:.1f} basis points (bps). "
        f"Classification: {risk_label}. "
        f"The spread compensates bond buyers for the risk that the issuer defaults. "
        f"Governments (UK, US etc.) rarely default, so their bonds are 'risk-free'. "
        f"Corporations can default, so investors demand extra yield (the spread) to compensate."
    )
    return {
        "risky_yield": round(risky_yield, 6),
        "risky_yield_pct": round(risky_yield * 100, 4),
        "risk_free_yield": round(risk_free_yield, 6),
        "risk_free_yield_pct": round(risk_free_yield * 100, 4),
        "credit_spread": round(spread, 6),
        "credit_spread_pct": round(spread * 100, 4),
        "credit_spread_bps": round(spread_bps, 2),
        "risk_classification": risk_label,
        "explanation": explanation,
    }


# ─── 20. Bid-Ask Spread ───────────────────────────────────────────────────

def bid_ask_spread(ask_price: float, bid_price: float) -> dict:
    """
    Bid-Ask spread = ask price − bid price.
    The sell-side earns this spread for providing liquidity.
    """
    if ask_price < bid_price:
        raise ValueError("Ask price must be ≥ bid price.")
    spread = ask_price - bid_price
    mid = (ask_price + bid_price) / 2
    spread_pct = (spread / mid) * 100 if mid > 0 else 0.0
    round_trip_cost = spread  # cost of buying then immediately selling

    explanation = (
        f"Bid (what market makers will BUY at): ${bid_price:,.4f}. "
        f"Ask (what market makers will SELL at): ${ask_price:,.4f}. "
        f"Mid price: ${mid:,.4f}. Spread: ${spread:,.4f} = {spread_pct:.4f}% of mid. "
        f"If you buy immediately then sell, you lose the full spread (${round_trip_cost:,.4f}). "
        f"This is how market makers (sell-side) profit – they buy low (bid) and sell high (ask). "
        f"Wide spreads = illiquid market or high risk. Tight spreads = liquid, competitive market."
    )
    return {
        "ask_price": round(ask_price, 4),
        "bid_price": round(bid_price, 4),
        "mid_price": round(mid, 4),
        "spread": round(spread, 4),
        "spread_pct_of_mid": round(spread_pct, 6),
        "round_trip_cost": round(round_trip_cost, 4),
        "explanation": explanation,
    }


# ─── 21. Short Sale P&L ───────────────────────────────────────────────────

def short_sale_pnl(
    shares: int,
    borrow_price: float,
    short_price: float,
    cover_price: float,
    borrow_rate: float,
    holding_years: float,
    use_compound: bool = True,
) -> dict:
    """
    Compute the net profit/loss of a short sale including financing costs.
    Mirrors the MNQ example from Lesson 3 §7.
    """
    if shares <= 0:
        raise ValueError("shares must be positive.")

    borrowed_value = shares * borrow_price
    proceeds = shares * short_price
    cover_cost = shares * cover_price
    gross_pnl = proceeds - cover_cost

    if use_compound:
        financing_cost = borrowed_value * ((1 + borrow_rate) ** holding_years - 1)
    else:
        financing_cost = borrowed_value * borrow_rate * holding_years

    net_pnl = gross_pnl - financing_cost
    return_pct = (net_pnl / borrowed_value) * 100 if borrowed_value > 0 else 0

    outcome = "PROFITABLE ✅" if net_pnl > 0 else "LOSS ❌"
    price_move = ((cover_price - short_price) / short_price) * 100  # + = bad for short seller

    explanation = (
        f"Short sale of {shares:,} shares. "
        f"Borrowed at ${borrow_price:.2f}/share → collateral value = ${borrowed_value:,.2f}. "
        f"Sold short at ${short_price:.2f} → proceeds = ${proceeds:,.2f}. "
        f"Covered (bought back) at ${cover_price:.2f} → cost = ${cover_cost:,.2f}. "
        f"Gross P&L from price move: ${gross_pnl:,.2f} "
        f"(stock {'fell' if cover_price < short_price else 'rose'} {abs(price_move):.2f}%). "
        f"Financing cost ({holding_years:.2f} yr at {borrow_rate*100:.2f}%, "
        f"{'compound' if use_compound else 'simple'}): ${financing_cost:,.2f}. "
        f"Net P&L: ${net_pnl:,.2f} ({return_pct:.2f}% return on collateral). "
        f"Outcome: {outcome}. "
        f"Short selling bets the price FALLS. You sell high, buy back low – "
        f"but you pay interest while waiting, so the stock must fall ENOUGH to cover the financing."
    )
    return {
        "shares": shares,
        "borrow_price": round(borrow_price, 4),
        "short_price": round(short_price, 4),
        "cover_price": round(cover_price, 4),
        "borrowed_value": round(borrowed_value, 2),
        "short_proceeds": round(proceeds, 2),
        "cover_cost": round(cover_cost, 2),
        "gross_pnl": round(gross_pnl, 2),
        "borrow_rate_pct": round(borrow_rate * 100, 4),
        "holding_years": round(holding_years, 4),
        "financing_cost": round(financing_cost, 2),
        "net_pnl": round(net_pnl, 2),
        "return_on_collateral_pct": round(return_pct, 4),
        "interest_method": "compound" if use_compound else "simple",
        "profitable": net_pnl > 0,
        "outcome": outcome,
        "explanation": explanation,
    }


# ─── 22. Short Interest Ratio ─────────────────────────────────────────────

def short_interest_ratio(shares_shorted: float, public_float: float) -> dict:
    """
    SIR = shares_shorted / public_float × 100
    Can exceed 100% due to chains of lending & re-shorting (Lesson 3 §9).
    """
    if public_float <= 0:
        raise ValueError("public_float must be positive.")
    ratio = (shares_shorted / public_float) * 100

    if ratio > 100:
        squeeze_risk = "EXTREME – Short interest EXCEEDS the float. A squeeze could be catastrophic."
        squeeze_label = "EXTREME"
    elif ratio > 30:
        squeeze_risk = "VERY HIGH – Heavy short interest. Any positive catalyst could ignite a squeeze."
        squeeze_label = "VERY HIGH"
    elif ratio > 20:
        squeeze_risk = "HIGH – Notable short interest. Watch for sudden price spikes."
        squeeze_label = "HIGH"
    elif ratio > 10:
        squeeze_risk = "ELEVATED – Above average. Bears are positioned significantly against this stock."
        squeeze_label = "ELEVATED"
    else:
        squeeze_risk = "NORMAL – Short interest is at typical levels."
        squeeze_label = "NORMAL"

    explanation = (
        f"Shares shorted: {shares_shorted:,.0f}. Public float: {public_float:,.0f}. "
        f"Short Interest Ratio: {ratio:.2f}% of the float. "
        f"Squeeze risk: {squeeze_label}. {squeeze_risk} "
        f"Short interest can exceed 100% because shares can be lent, shorted, then the buyer "
        f"lends them again for another short – creating a chain. This is why GameStop (GME) "
        f"reached 140%+ short interest in early 2021, triggering a historic short squeeze."
    )
    return {
        "shares_shorted": round(shares_shorted, 0),
        "public_float": round(public_float, 0),
        "short_interest_ratio_pct": round(ratio, 4),
        "exceeds_float": shares_shorted > public_float,
        "squeeze_risk_label": squeeze_label,
        "squeeze_risk_detail": squeeze_risk,
        "explanation": explanation,
    }


# ─── 23. Bond Price-Yield Sensitivity Schedule ───────────────────────────

def bond_price_yield_schedule(
    face_value: float,
    coupon_rate: float,
    years: int,
    yield_min: float = 0.001,
    yield_max: float = 0.15,
    steps: int = 50,
    frequency: int = 1,
) -> list[dict]:
    """
    Returns a table of bond prices across a range of discount rates.
    Illustrates the inverse price-yield relationship (Lesson 3 §2-3).
    """
    if steps < 2:
        raise ValueError("steps must be at least 2.")
    schedule = []
    step_size = (yield_max - yield_min) / (steps - 1)
    for i in range(steps):
        y = yield_min + i * step_size
        if frequency == 2:
            result = bond_price_semiannual(face_value, coupon_rate, years, y)
        else:
            result = bond_price_annual(face_value, coupon_rate, years, y)
        schedule.append({
            "yield": round(y, 6),
            "yield_pct": round(y * 100, 4),
            "bond_price": result["bond_price"],
            "par_status": result["par_status"],
            "price_to_par_pct": round((result["bond_price"] / face_value) * 100, 4),
        })
    return schedule


# ─── 24. Short Squeeze Scenario Analyser ──────────────────────────────────

def short_squeeze_scenario(
    shares_outstanding: float,
    shares_lendable: float,
    n_lending_chains: int,
    initial_price: float,
    squeeze_price_multiple: float,   # e.g. 2.0 = price doubles
    avg_short_entry_price: float,
    borrow_rate: float,
    days_held: float,
) -> dict:
    """
    Models the mechanics of a short squeeze (Lesson 3 §9).
    Shows how lending chains amplify short interest and losses.
    """
    total_shares_shorted = shares_lendable * n_lending_chains
    sir = (total_shares_shorted / shares_outstanding) * 100

    squeeze_price = initial_price * squeeze_price_multiple
    loss_per_share = squeeze_price - avg_short_entry_price
    total_gross_loss = total_shares_shorted * loss_per_share

    borrowed_value = total_shares_shorted * avg_short_entry_price
    financing_cost = borrowed_value * borrow_rate * (days_held / 365)
    total_loss = total_gross_loss + financing_cost

    explanation = (
        f"Company has {shares_outstanding:,.0f} shares. {shares_lendable:,.0f} are lendable. "
        f"After {n_lending_chains} lending chains (A→B→C etc.), total shares shorted = "
        f"{total_shares_shorted:,.0f} = {sir:.1f}% of float. "
        f"Stock was ${initial_price:.2f}. Short sellers entered at avg ${avg_short_entry_price:.2f}. "
        f"Squeeze pushes price to ${squeeze_price:.2f} ({(squeeze_price_multiple-1)*100:.0f}% rise). "
        f"Gross loss per share: ${loss_per_share:.2f}. "
        f"Total gross loss: ${total_gross_loss:,.2f}. "
        f"Financing cost ({days_held:.0f} days @ {borrow_rate*100:.2f}%): ${financing_cost:,.2f}. "
        f"Total combined loss: ${total_loss:,.2f}. "
        f"This is how a short squeeze spirals – rising prices force panicked cover buying, "
        f"which raises prices further, triggering more forced covers. A feedback loop."
    )
    return {
        "shares_outstanding": round(shares_outstanding, 0),
        "shares_lendable": round(shares_lendable, 0),
        "n_lending_chains": n_lending_chains,
        "total_shares_shorted": round(total_shares_shorted, 0),
        "short_interest_ratio_pct": round(sir, 2),
        "exceeds_float": total_shares_shorted > shares_outstanding,
        "initial_price": round(initial_price, 2),
        "squeeze_price": round(squeeze_price, 2),
        "avg_short_entry_price": round(avg_short_entry_price, 2),
        "loss_per_share": round(loss_per_share, 2),
        "total_gross_loss": round(total_gross_loss, 2),
        "financing_cost": round(financing_cost, 2),
        "total_combined_loss": round(total_loss, 2),
        "explanation": explanation,
    }