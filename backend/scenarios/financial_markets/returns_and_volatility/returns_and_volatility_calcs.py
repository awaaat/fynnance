"""
financial_calcs.py  ──  Return and Volatility Formula Engine
=============================================================
Covers ALL formulas from WQU Financial Markets M2, Lessons 1, 2, 3 & 4.

Lesson 1 – Introducing Stocks and Cryptocurrencies
    Stock return with dividends, Gordon Growth Model (GGM),
    Multistage GGM (mGGM), H-Model (simple + true multistage),
    market cap calculation, equity valuation signal.

Lesson 2 – Types of Stocks and Cryptocurrencies
    Market capitalisation, cap-tier classification, share split analysis,
    dilution impact, dividend yield, price dynamics.

Lesson 3 – Measuring the Performance of Stocks and Cryptocurrencies
    Arithmetic return, log return, total return with dividends,
    net return (with commissions), holding period return,
    annualisation / de-annualisation, cumulative return
    (compounding + rebalanced), price range volatility,
    variance, standard deviation, coefficient of variation, Sharpe ratio.

Lesson 4 – Modelling the Performance of Stocks and Cryptocurrencies
    Pearson skewness, sample skewness, sample kurtosis, excess kurtosis,
    normal-distribution probability bands (68/95/99.7 rule),
    lognormal price simulation, mixture-of-normals kurtosis estimator,
    normality signal (is excess kurtosis acceptable?).

All functions are pure Python (stdlib + math only) for easy unit testing.
Lay-friendly explanations returned with every result.
"""

from __future__ import annotations
import math
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════
# ─── LESSON 1 ─── INTRODUCING STOCKS AND CRYPTOCURRENCIES ──────────────────
# ═══════════════════════════════════════════════════════════════════════════

# ─── 1. Stock Return (arithmetic, total, with dividends) ──────────────────

def stock_arithmetic_return(
    price_buy: float,
    price_sell: float,
    dividends: float = 0.0,
    commission_buy: float = 0.0,
    commission_sell: float = 0.0,
) -> dict:
    """
    Arithmetic / percent total return on a stock investment.

    r = (S_sell + D - S_buy) / S_buy   (no commission)
    net_r = (S_sell + D - S_buy - commissions) / (S_buy + commission_buy)
    """
    if price_buy <= 0 or price_sell <= 0:
        raise ValueError("Prices must be positive.")

    gross_return = (price_sell + dividends - price_buy) / price_buy
    capital_gain = (price_sell - price_buy) / price_buy
    dividend_yield_on_cost = dividends / price_buy

    total_cost = price_buy + commission_buy
    total_proceeds = price_sell + dividends - commission_sell
    net_return = (total_proceeds - total_cost) / total_cost

    if gross_return > 0:
        outcome = "GAIN ✅"
    elif gross_return < 0:
        outcome = "LOSS ❌"
    else:
        outcome = "BREAK EVEN"

    explanation = (
        f"Bought at ${price_buy:.4f}, sold at ${price_sell:.4f}. "
        f"Dividends received: ${dividends:.4f}. "
        f"Capital gain component: {capital_gain*100:.4f}%. "
        f"Dividend yield on cost: {dividend_yield_on_cost*100:.4f}%. "
        f"Gross total return: {gross_return*100:.4f}%. "
        + (f"Net return after commissions: {net_return*100:.4f}%. " if (commission_buy + commission_sell) > 0 else "") +
        f"Outcome: {outcome}. "
        f"The arithmetic return answers: 'What % did I make relative to what I put in?'"
    )
    return {
        "price_buy": round(price_buy, 4),
        "price_sell": round(price_sell, 4),
        "dividends": round(dividends, 4),
        "commission_buy": round(commission_buy, 4),
        "commission_sell": round(commission_sell, 4),
        "capital_gain_pct": round(capital_gain * 100, 6),
        "dividend_yield_pct": round(dividend_yield_on_cost * 100, 6),
        "gross_return": round(gross_return, 6),
        "gross_return_pct": round(gross_return * 100, 6),
        "net_return": round(net_return, 6),
        "net_return_pct": round(net_return * 100, 6),
        "outcome": outcome,
        "explanation": explanation,
    }


# ─── 2. Logarithmic Return ────────────────────────────────────────────────

def stock_log_return(
    price_buy: float,
    price_sell: float,
    dividends: float = 0.0,
) -> dict:
    """
    Log return: r̃ = ln(S_sell / S_buy)
    With dividend: r̃ = ln((S_sell + D) / S_buy)
    """
    if price_buy <= 0 or price_sell <= 0:
        raise ValueError("Prices must be positive.")

    log_ret = math.log((price_sell + dividends) / price_buy)
    arith_ret = (price_sell + dividends - price_buy) / price_buy
    diff = arith_ret - log_ret

    explanation = (
        f"Bought at ${price_buy:.4f}, sold at ${price_sell:.4f}"
        + (f" (+ ${dividends:.4f} dividend)" if dividends > 0 else "") + ". "
        f"Log return: {log_ret*100:.4f}%. "
        f"Arithmetic return: {arith_ret*100:.4f}%. "
        f"Difference: {diff*100:.6f}% — log returns are slightly lower (more conservative). "
        f"Log returns are preferred in quant finance because they are additive across time "
        f"(you can sum daily log returns to get the total log return), whereas arithmetic "
        f"returns must be multiplied (compounded). They also assume prices are log-normally "
        f"distributed, which is theoretically sounder."
    )
    return {
        "price_buy": round(price_buy, 4),
        "price_sell": round(price_sell, 4),
        "dividends": round(dividends, 4),
        "log_return": round(log_ret, 6),
        "log_return_pct": round(log_ret * 100, 4),
        "arithmetic_return": round(arith_ret, 6),
        "arithmetic_return_pct": round(arith_ret * 100, 4),
        "difference_pct": round(diff * 100, 6),
        "explanation": explanation,
    }


# ─── 3. Cumulative Return (compounding vs rebalancing) ────────────────────

def cumulative_return(returns: list[float], mode: str = "compound") -> dict:
    """
    Cumulative return over a sequence of period returns.

    mode='compound'   → r_total = Π(1 + r_i) - 1   (buy and hold; gains reinvested)
    mode='rebalanced' → R_total = Σ r_i              (profits extracted each period)

    Returns are passed as decimals, e.g. [0.05, -0.02, 0.10]
    """
    if not returns:
        raise ValueError("returns list cannot be empty.")

    n = len(returns)

    # Compound (buy-and-hold)
    compound_product = 1.0
    running = []
    for i, r in enumerate(returns):
        compound_product *= (1 + r)
        running.append(round(compound_product - 1, 6))
    compound_total = compound_product - 1

    # Rebalanced (sum)
    rebalanced_total = sum(returns)

    diff = compound_total - rebalanced_total

    explanation = (
        f"Over {n} periods with returns {[round(r*100,2) for r in returns]}%: "
        f"Buy-and-hold (compound) total = {compound_total*100:.4f}%. "
        f"Rebalanced (sum) total = {rebalanced_total*100:.4f}%. "
        f"Compound is {'higher' if diff > 0 else 'lower'} by {abs(diff)*100:.4f}%. "
        f"Compounding grows your entire balance each period (interest on interest). "
        f"Rebalancing resets your position to the original level each period — you take "
        f"profits out or top up losses. Both approaches are used in real funds."
    )
    return {
        "n_periods": n,
        "period_returns_pct": [round(r * 100, 4) for r in returns],
        "compound_total_return": round(compound_total, 6),
        "compound_total_return_pct": round(compound_total * 100, 4),
        "rebalanced_total_return": round(rebalanced_total, 6),
        "rebalanced_total_return_pct": round(rebalanced_total * 100, 4),
        "running_compound_returns_pct": [round(r * 100, 4) for r in running],
        "compound_vs_rebalanced_diff_pct": round(diff * 100, 6),
        "explanation": explanation,
    }


# ─── 4. Annualisation / De-Annualisation ──────────────────────────────────

def annualise_return(
    period_return: float,
    periods_per_year: float,
) -> dict:
    """
    Annualised return from a sub-annual period return.
    Uses compound method: r_annual = (1 + r_period)^(periods_per_year) - 1
    """
    if period_return <= -1:
        raise ValueError("period_return must be > -1 (can't lose more than 100%).")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")

    annualised = (1 + period_return) ** periods_per_year - 1
    simple_annualised = period_return * periods_per_year  # naive linear

    period_label_map = {
        252: "daily (trading days)",
        365: "daily (calendar)",
        52: "weekly",
        12: "monthly",
        4: "quarterly",
        2: "semi-annual",
        1: "annual",
    }
    period_label = period_label_map.get(int(periods_per_year), f"{periods_per_year}x/year")

    explanation = (
        f"Period return: {period_return*100:.4f}% ({period_label}). "
        f"Annualised (compound method): {annualised*100:.4f}%. "
        f"Simple linear annualisation: {simple_annualised*100:.4f}%. "
        f"The compound method is more accurate; the linear method overstates for high returns. "
        f"CAUTION: Annualised returns extrapolated from short periods can be misleading "
        f"(e.g., a lucky 10% daily return does not mean 3,650% per year is achievable). "
        f"GIPS standards require funds to present partial-year returns as-is, not annualised."
    )
    return {
        "period_return": round(period_return, 6),
        "period_return_pct": round(period_return * 100, 4),
        "periods_per_year": periods_per_year,
        "annualised_compound": round(annualised, 6),
        "annualised_compound_pct": round(annualised * 100, 4),
        "annualised_simple": round(simple_annualised, 6),
        "annualised_simple_pct": round(simple_annualised * 100, 4),
        "explanation": explanation,
    }


def deannualise_return(
    annualised_return: float,
    periods_per_year: float,
) -> dict:
    """
    Convert a (possibly misleading) annualised return back to its true period return.
    r_period = (1 + r_annual)^(1/periods_per_year) - 1
    """
    if annualised_return <= -1:
        raise ValueError("annualised_return must be > -1.")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")

    period_return = (1 + annualised_return) ** (1 / periods_per_year) - 1

    explanation = (
        f"Claimed annualised return: {annualised_return*100:.4f}%. "
        f"True period ({1/periods_per_year*12:.1f}-month) return: {period_return*100:.4f}%. "
        f"A savvy investor should always de-annualise reported returns to see the actual "
        f"performance for the period shown. This is the inverse of the annualisation formula."
    )
    return {
        "annualised_return": round(annualised_return, 6),
        "annualised_return_pct": round(annualised_return * 100, 4),
        "periods_per_year": periods_per_year,
        "period_return": round(period_return, 6),
        "period_return_pct": round(period_return * 100, 4),
        "explanation": explanation,
    }


# ─── 5. Holding Period Return ─────────────────────────────────────────────

def holding_period_return(
    initial_value: float,
    final_value: float,
) -> dict:
    """
    HPR = (Final - Initial) / Initial.
    Not time-normalised — just measures profit/loss regardless of duration.
    """
    if initial_value <= 0:
        raise ValueError("Initial value must be positive.")
    hpr = (final_value - initial_value) / initial_value
    dollar_gain = final_value - initial_value

    explanation = (
        f"Invested ${initial_value:,.2f}, grew to ${final_value:,.2f}. "
        f"Dollar gain: ${dollar_gain:,.2f}. "
        f"Holding Period Return: {hpr*100:.4f}%. "
        f"This tells you what % you made over the entire holding period, "
        f"regardless of whether it took 1 day or 10 years. "
        f"It does NOT tell you how fast you made it — you need the holding duration for that."
    )
    return {
        "initial_value": round(initial_value, 2),
        "final_value": round(final_value, 2),
        "dollar_gain": round(dollar_gain, 2),
        "holding_period_return": round(hpr, 6),
        "holding_period_return_pct": round(hpr * 100, 4),
        "profitable": dollar_gain > 0,
        "explanation": explanation,
    }


# ─── 6. Gordon Growth Model (GGM / DDM) ───────────────────────────────────

def gordon_growth_model(
    d1: float,
    growth_rate: float,
    cost_of_equity: float,
    current_price: Optional[float] = None,
    d0: Optional[float] = None,
) -> dict:
    """
    GGM (Dividend Discount Model): P0 = D1 / (k - g)
    If d0 (last paid dividend) is provided instead of d1, we compute D1 = D0*(1+g).
    Optionally compare to current market price to generate a buy/sell signal.
    """
    if d0 is not None and d1 is None:
        d1 = d0 * (1 + growth_rate)
    if d1 is None:
        raise ValueError("Must provide either d1 (expected next dividend) or d0 (last paid).")
    if cost_of_equity <= growth_rate:
        raise ValueError(
            "cost_of_equity (k) must be strictly greater than growth_rate (g) "
            "for the GGM to produce a finite, positive value."
        )

    fair_value = d1 / (cost_of_equity - growth_rate)

    signal = None
    signal_detail = ""
    if current_price is not None:
        premium = (current_price - fair_value) / fair_value * 100
        if current_price > fair_value * 1.05:
            signal = "OVERVALUED – SELL / AVOID"
            signal_detail = (
                f"Current price ${current_price:.2f} is {premium:.1f}% ABOVE fair value. "
                f"The market is paying too much. A rational investor should sell or short."
            )
        elif current_price < fair_value * 0.95:
            signal = "UNDERVALUED – BUY"
            signal_detail = (
                f"Current price ${current_price:.2f} is {abs(premium):.1f}% BELOW fair value. "
                f"The market is underpricing the stock. Value investors would buy."
            )
        else:
            signal = "FAIRLY VALUED – HOLD"
            signal_detail = (
                f"Current price ${current_price:.2f} is within 5% of fair value ${fair_value:.2f}. "
                f"Stock appears fairly priced."
            )

    explanation = (
        f"Gordon Growth Model (GGM / DDM): P₀ = D₁ / (k − g). "
        f"D₁ (expected next dividend) = ${d1:.4f}. "
        f"g (dividend growth rate) = {growth_rate*100:.2f}%. "
        f"k (cost of equity / required return) = {cost_of_equity*100:.2f}%. "
        f"GGM Fair Value = ${fair_value:.4f}. "
        + (signal_detail if signal else "") +
        f" The GGM assumes dividends grow at a constant rate forever. It only applies "
        f"to dividend-paying, stable companies. For start-ups or growth companies "
        f"(e.g., early Amazon), the model is not appropriate."
    )
    return {
        "d1": round(d1, 4),
        "growth_rate": round(growth_rate, 6),
        "growth_rate_pct": round(growth_rate * 100, 4),
        "cost_of_equity": round(cost_of_equity, 6),
        "cost_of_equity_pct": round(cost_of_equity * 100, 4),
        "fair_value": round(fair_value, 4),
        "current_price": round(current_price, 4) if current_price else None,
        "valuation_signal": signal,
        "signal_detail": signal_detail,
        "explanation": explanation,
    }


# ─── 7. Multistage GGM (mGGM) ─────────────────────────────────────────────

def multistage_ggm(
    d0: float,
    g_high: float,
    n_high: int,
    g_stable: float,
    cost_of_equity: float,
    current_price: Optional[float] = None,
) -> dict:
    """
    Two-stage Gordon Growth Model:
    P₀ = Σ_{t=1}^{n} [D0(1+g_H)^t / (1+k)^t] + [D0(1+g_H)^n (1+g_L)] / [(k-g_L)(1+k)^n]

    Allows a high-growth period of n years then stable perpetual growth.
    """
    if cost_of_equity <= g_stable:
        raise ValueError("cost_of_equity must be > g_stable for a finite terminal value.")

    # Stage 1: PV of dividends during high-growth period
    stage1_pv = 0.0
    stage1_cfs = []
    for t in range(1, n_high + 1):
        dt = d0 * (1 + g_high) ** t
        pv_dt = dt / (1 + cost_of_equity) ** t
        stage1_pv += pv_dt
        stage1_cfs.append({"year": t, "dividend": round(dt, 4), "pv": round(pv_dt, 4)})

    # Stage 2: Terminal value (Gordon formula at year n, discounted back)
    d_n_plus_1 = d0 * (1 + g_high) ** n_high * (1 + g_stable)
    terminal_value = d_n_plus_1 / (cost_of_equity - g_stable)
    pv_terminal = terminal_value / (1 + cost_of_equity) ** n_high

    fair_value = stage1_pv + pv_terminal

    signal = None
    if current_price:
        pct = (current_price - fair_value) / fair_value * 100
        if current_price > fair_value * 1.05:
            signal = f"OVERVALUED by {pct:.1f}% – consider selling"
        elif current_price < fair_value * 0.95:
            signal = f"UNDERVALUED by {abs(pct):.1f}% – potential buy opportunity"
        else:
            signal = "FAIRLY VALUED"

    explanation = (
        f"Multistage GGM: high growth of {g_high*100:.2f}% for {n_high} years, "
        f"then stable {g_stable*100:.2f}% in perpetuity. "
        f"Cost of equity: {cost_of_equity*100:.2f}%. "
        f"Stage 1 PV (dividends years 1–{n_high}): ${stage1_pv:.4f}. "
        f"Terminal value at year {n_high}: ${terminal_value:.4f} → PV = ${pv_terminal:.4f}. "
        f"Total Fair Value: ${fair_value:.4f}. "
        + (f"Market price: ${current_price:.2f}. Signal: {signal}." if current_price else "") +
        f" This model is better than the basic GGM for companies transitioning from "
        f"fast growth to maturity (e.g., Microsoft from 1986–2003)."
    )
    return {
        "d0": round(d0, 4),
        "g_high_pct": round(g_high * 100, 4),
        "n_high_years": n_high,
        "g_stable_pct": round(g_stable * 100, 4),
        "cost_of_equity_pct": round(cost_of_equity * 100, 4),
        "stage1_pv": round(stage1_pv, 4),
        "stage1_cashflows": stage1_cfs,
        "terminal_value": round(terminal_value, 4),
        "pv_terminal": round(pv_terminal, 4),
        "fair_value": round(fair_value, 4),
        "current_price": current_price,
        "valuation_signal": signal,
        "explanation": explanation,
    }


# ─── 8. H-Model (Linearly Declining Growth Rate) ─────────────────────────

def h_model(
    d0: float,
    g_high: float,
    g_stable: float,
    h: float,
    cost_of_equity: float,
    current_price: Optional[float] = None,
) -> dict:
    """
    H-Model (closed form):
    P₀ = D₀ / (k - g_L) × [(1 + g_L) + H × (g_H - g_L)]

    Stage 1: 1 period of high growth.
    Stage 2: Growth declines linearly from g_H to g_L over H periods.
    Stage 3: Perpetual growth at g_L from period H+1 on.
    """
    if cost_of_equity <= g_stable:
        raise ValueError("cost_of_equity must be > g_stable.")

    fair_value = (d0 / (cost_of_equity - g_stable)) * ((1 + g_stable) + h * (g_high - g_stable))

    signal = None
    if current_price:
        pct = (current_price - fair_value) / fair_value * 100
        if current_price > fair_value * 1.05:
            signal = f"OVERVALUED by {pct:.1f}%"
        elif current_price < fair_value * 0.95:
            signal = f"UNDERVALUED by {abs(pct):.1f}%"
        else:
            signal = "FAIRLY VALUED"

    explanation = (
        f"H-Model (linearly declining growth). "
        f"D₀ = ${d0:.4f}. Initial high growth = {g_high*100:.2f}%. "
        f"Stable growth = {g_stable*100:.2f}%. Transition half-life H = {h:.1f} periods. "
        f"Cost of equity = {cost_of_equity*100:.2f}%. "
        f"GGM Fair Value = ${fair_value:.4f}. "
        + (f"Current price ${current_price:.2f}. Signal: {signal}." if current_price else "") +
        f" The H-model is a shortcut for valuing companies where growth decelerates "
        f"gradually — it avoids building a full year-by-year schedule and yields a "
        f"clean closed-form answer."
    )
    return {
        "d0": round(d0, 4),
        "g_high_pct": round(g_high * 100, 4),
        "g_stable_pct": round(g_stable * 100, 4),
        "h_periods": round(h, 2),
        "cost_of_equity_pct": round(cost_of_equity * 100, 4),
        "fair_value": round(fair_value, 4),
        "current_price": current_price,
        "valuation_signal": signal,
        "explanation": explanation,
    }


# ═══════════════════════════════════════════════════════════════════════════
# ─── LESSON 2 ─── TYPES OF STOCKS AND CRYPTOCURRENCIES ─────────────────────
# ═══════════════════════════════════════════════════════════════════════════

# ─── 9. Market Capitalisation ─────────────────────────────────────────────

def market_cap(shares_outstanding: float, share_price: float) -> dict:
    """
    Market Cap = Shares Outstanding × Current Share Price.
    Classifies company into Large / Mid / Small / Micro cap.
    """
    if shares_outstanding <= 0 or share_price <= 0:
        raise ValueError("Shares and price must be positive.")

    cap = shares_outstanding * share_price
    cap_billion = cap / 1e9

    if cap_billion >= 10:
        tier = "LARGE CAP"
        tier_desc = "Established blue-chip company. Generally safer, lower growth volatility."
    elif cap_billion >= 2:
        tier = "MID CAP"
        tier_desc = "Mid-sized, often in a growth phase. Moderate risk/reward."
    elif cap_billion >= 0.3:
        tier = "SMALL CAP"
        tier_desc = "Smaller, higher potential growth but more volatile."
    else:
        tier = "MICRO CAP"
        tier_desc = "Very small company. High risk, possible high reward. Limited liquidity."

    explanation = (
        f"Market Cap = {shares_outstanding:,.0f} shares × ${share_price:.4f}/share "
        f"= ${cap:,.2f} (${cap_billion:.3f}B). "
        f"Tier: {tier}. {tier_desc} "
        f"Market cap is the simplest measure of a company's size. A takeover buyer "
        f"would need at least this amount (plus a premium of typically 20–40%) to "
        f"acquire the company."
    )
    return {
        "shares_outstanding": round(shares_outstanding, 0),
        "share_price": round(share_price, 4),
        "market_cap": round(cap, 2),
        "market_cap_billions": round(cap_billion, 4),
        "cap_tier": tier,
        "tier_description": tier_desc,
        "explanation": explanation,
    }


# ─── 10. Share Split Analysis ────────────────────────────────────────────

def share_split(
    shares_before: float,
    price_before: float,
    split_ratio: float,
) -> dict:
    """
    Analyses the effect of a stock split (or reverse split).
    split_ratio = 2 → 2-for-1 split; 0.5 → 1-for-2 reverse split.
    Market cap is unchanged by splits.
    """
    if split_ratio <= 0:
        raise ValueError("split_ratio must be positive.")

    shares_after = shares_before * split_ratio
    price_after = price_before / split_ratio
    market_cap_before = shares_before * price_before
    market_cap_after = shares_after * price_after

    split_type = "SPLIT" if split_ratio > 1 else "REVERSE SPLIT"
    lot_cost_before = 100 * price_before
    lot_cost_after = 100 * price_after

    explanation = (
        f"{'Forward' if split_ratio > 1 else 'Reverse'} split: {split_ratio}:1. "
        f"Before: {shares_before:,.0f} shares at ${price_before:.4f}. "
        f"After: {shares_after:,.0f} shares at ${price_after:.4f}. "
        f"Market cap unchanged: ${market_cap_before:,.2f}. "
        f"A standard 100-share lot now costs ${lot_cost_after:.2f} vs ${lot_cost_before:.2f} before. "
        f"Splits do NOT create or destroy value — they just make the price more accessible. "
        f"Apple's 4-for-1 split in 2020 brought its price from ~$500 to ~$125, "
        f"making it affordable for small investors."
    )
    return {
        "split_ratio": split_ratio,
        "split_type": split_type,
        "shares_before": round(shares_before, 0),
        "price_before": round(price_before, 4),
        "shares_after": round(shares_after, 0),
        "price_after": round(price_after, 4),
        "market_cap_before": round(market_cap_before, 2),
        "market_cap_after": round(market_cap_after, 2),
        "market_cap_unchanged": round(abs(market_cap_before - market_cap_after), 4) < 0.01,
        "lot_100_shares_cost_before": round(lot_cost_before, 2),
        "lot_100_shares_cost_after": round(lot_cost_after, 2),
        "explanation": explanation,
    }


# ─── 11. Dividend Yield ───────────────────────────────────────────────────

def dividend_yield(
    annual_dividend_per_share: float,
    share_price: float,
) -> dict:
    """
    Dividend yield = Annual DPS / Share Price.
    Compares vs typical 10-year Treasury yield benchmark.
    """
    if share_price <= 0:
        raise ValueError("Share price must be positive.")

    dy = annual_dividend_per_share / share_price
    treasury_benchmark = 0.045  # approximate 10-year Treasury yield

    if annual_dividend_per_share == 0:
        income_label = "GROWTH STOCK (no dividend)"
        income_note = "Company retains all earnings for reinvestment. Investors rely on capital appreciation."
    elif dy > treasury_benchmark:
        income_label = "HIGH-YIELD INCOME STOCK"
        income_note = f"Yield ({dy*100:.2f}%) exceeds the ~{treasury_benchmark*100:.1f}% Treasury benchmark — attractive for income investors."
    elif dy > 0.01:
        income_label = "INCOME STOCK"
        income_note = f"Yield ({dy*100:.2f}%) provides steady income, though below Treasury rate."
    else:
        income_label = "LOW-YIELD STOCK"
        income_note = "Minimal dividend. Mostly a growth play."

    explanation = (
        f"Annual dividend per share: ${annual_dividend_per_share:.4f}. "
        f"Share price: ${share_price:.4f}. "
        f"Dividend yield: {dy*100:.4f}%. "
        f"Classification: {income_label}. {income_note} "
        f"Dividend yield is like the 'interest rate' of a stock — it tells you what "
        f"percentage income you earn from dividends relative to what you paid."
    )
    return {
        "annual_dividend_per_share": round(annual_dividend_per_share, 4),
        "share_price": round(share_price, 4),
        "dividend_yield": round(dy, 6),
        "dividend_yield_pct": round(dy * 100, 4),
        "treasury_benchmark_pct": treasury_benchmark * 100,
        "income_classification": income_label,
        "income_note": income_note,
        "explanation": explanation,
    }


# ═══════════════════════════════════════════════════════════════════════════
# ─── LESSON 3 ─── MEASURING PERFORMANCE ────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

# ─── 12. Descriptive Statistics on Returns ────────────────────────────────

def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _variance(values: list[float], ddof: int = 1) -> float:
    """Sample variance (ddof=1) or population variance (ddof=0)."""
    n = len(values)
    if n <= ddof:
        raise ValueError(f"Need at least {ddof+1} data points.")
    mu = _mean(values)
    return sum((x - mu) ** 2 for x in values) / (n - ddof)


def return_statistics(returns: list[float]) -> dict:
    """
    Compute mean, variance, std dev, min, max, price range
    on a list of returns (as decimals).
    Returns lay-friendly explanations of each measure.
    """
    if len(returns) < 2:
        raise ValueError("Need at least 2 return observations.")

    n = len(returns)
    mu = _mean(returns)
    var = _variance(returns)
    std = math.sqrt(var)
    min_r = min(returns)
    max_r = max(returns)
    price_range = max_r - min_r

    # 68/95/99.7 rule bands (assumes normality)
    band_68 = (mu - std, mu + std)
    band_95 = (mu - 2 * std, mu + 2 * std)
    band_997 = (mu - 3 * std, mu + 3 * std)

    explanation = (
        f"Based on {n} return observations: "
        f"Mean (expected) return = {mu*100:.4f}%. "
        f"Standard deviation (volatility) = {std*100:.4f}%. "
        f"Variance = {var*10000:.6f}% squared. "
        f"Range (max−min) = {price_range*100:.4f}%. "
        f"Under normality assumption: "
        f"68% of returns fall between {band_68[0]*100:.4f}% and {band_68[1]*100:.4f}%. "
        f"95% fall between {band_95[0]*100:.4f}% and {band_95[1]*100:.4f}%. "
        f"99.7% fall between {band_997[0]*100:.4f}% and {band_997[1]*100:.4f}%. "
        f"Standard deviation is the 'expected distance' from the average return. "
        f"Variance is its square — less intuitive but mathematically useful."
    )
    return {
        "n_observations": n,
        "mean_return_pct": round(mu * 100, 6),
        "variance_pct_sq": round(var * 10000, 8),
        "std_dev_pct": round(std * 100, 6),
        "min_return_pct": round(min_r * 100, 6),
        "max_return_pct": round(max_r * 100, 6),
        "price_range_pct": round(price_range * 100, 6),
        "band_68_low_pct": round(band_68[0] * 100, 4),
        "band_68_high_pct": round(band_68[1] * 100, 4),
        "band_95_low_pct": round(band_95[0] * 100, 4),
        "band_95_high_pct": round(band_95[1] * 100, 4),
        "band_997_low_pct": round(band_997[0] * 100, 4),
        "band_997_high_pct": round(band_997[1] * 100, 4),
        "explanation": explanation,
    }


# ─── 13. Price Range Volatility ───────────────────────────────────────────

def price_range_volatility(
    daily_highs: list[float],
    daily_lows: list[float],
) -> dict:
    """
    Computes daily price ranges and average range as a simple volatility measure.
    Requires parallel lists of highs and lows.
    """
    if len(daily_highs) != len(daily_lows):
        raise ValueError("daily_highs and daily_lows must be the same length.")
    if not daily_highs:
        raise ValueError("Lists cannot be empty.")

    ranges = [h - l for h, l in zip(daily_highs, daily_lows)]
    avg_range = _mean(ranges)
    max_range = max(ranges)
    min_range = min(ranges)
    most_volatile_day = ranges.index(max_range) + 1

    daily_data = [
        {"day": i + 1, "high": round(h, 4), "low": round(l, 4),
         "range": round(r, 4)}
        for i, (h, l, r) in enumerate(zip(daily_highs, daily_lows, ranges))
    ]

    explanation = (
        f"Over {len(ranges)} trading sessions: "
        f"Average daily price range = ${avg_range:.4f}. "
        f"Most volatile session: Day {most_volatile_day} (range = ${max_range:.4f}). "
        f"Least volatile session: range = ${min_range:.4f}. "
        f"Price range (High − Low) is the simplest volatility measure. "
        f"A wider range means more uncertainty that day. "
        f"A lucky day trader who bought at the exact low and sold at the exact high "
        f"would have made ${max_range:.4f}/share on the most volatile day."
    )
    return {
        "n_sessions": len(ranges),
        "average_daily_range": round(avg_range, 4),
        "max_daily_range": round(max_range, 4),
        "min_daily_range": round(min_range, 4),
        "most_volatile_day": most_volatile_day,
        "daily_data": daily_data,
        "explanation": explanation,
    }


# ─── 14. Coefficient of Variation ────────────────────────────────────────

def coefficient_of_variation(
    mean_return: float,
    std_dev: float,
    asset_name: str = "Asset",
) -> dict:
    """
    CV = std_dev / mean_return.
    Lower CV = less volatility per unit of return = more efficient investment.
    Inputs as decimals (e.g. 0.05 = 5%).
    """
    if mean_return == 0:
        raise ValueError("mean_return cannot be zero (CV undefined).")

    cv = std_dev / mean_return

    if cv < 0:
        efficiency = "WARNING: Negative expected return — losing money. CV interpretation meaningless."
    elif cv < 0.5:
        efficiency = "EXCELLENT efficiency: low volatility per unit of return."
    elif cv < 1.0:
        efficiency = "GOOD efficiency."
    elif cv < 2.0:
        efficiency = "MODERATE efficiency: notable volatility for the return earned."
    else:
        efficiency = "POOR efficiency: very high volatility relative to return."

    explanation = (
        f"{asset_name}: Mean return = {mean_return*100:.4f}%, Std dev = {std_dev*100:.4f}%. "
        f"Coefficient of Variation (CV) = {cv:.4f}. "
        f"Interpretation: you must 'tolerate' {cv:.4f} units of volatility for every 1 unit of return. "
        f"Lower CV = better. {efficiency} "
        f"Think of CV as the 'price' of return, paid in volatility currency. "
        f"When comparing two stocks, the one with lower CV gives you more return per unit of risk."
    )
    return {
        "asset_name": asset_name,
        "mean_return_pct": round(mean_return * 100, 6),
        "std_dev_pct": round(std_dev * 100, 6),
        "coefficient_of_variation": round(cv, 6),
        "efficiency_label": efficiency,
        "explanation": explanation,
    }


# ─── 15. Sharpe Ratio ────────────────────────────────────────────────────

def sharpe_ratio(
    expected_return: float,
    risk_free_rate: float,
    std_dev: float,
    asset_name: str = "Asset",
) -> dict:
    """
    Sharpe Ratio = (Expected Return − Risk-Free Rate) / Std Dev.
    Higher = better (more return per unit of risk above the risk-free rate).
    """
    if std_dev <= 0:
        raise ValueError("std_dev must be positive.")

    market_premium = expected_return - risk_free_rate
    sharpe = market_premium / std_dev

    if sharpe >= 2.0:
        quality = "OUTSTANDING – world-class risk-adjusted return."
    elif sharpe >= 1.0:
        quality = "GOOD – solid risk-adjusted performance."
    elif sharpe >= 0.5:
        quality = "ACCEPTABLE – earning above risk-free, but volatility is high."
    elif sharpe > 0:
        quality = "POOR – barely beating the risk-free rate after adjusting for risk."
    else:
        quality = "NEGATIVE – underperforming a risk-free asset. Why take the risk?"

    explanation = (
        f"{asset_name}: Expected return = {expected_return*100:.4f}%. "
        f"Risk-free rate = {risk_free_rate*100:.4f}%. "
        f"Market premium = {market_premium*100:.4f}%. "
        f"Std dev = {std_dev*100:.4f}%. "
        f"Sharpe Ratio = {sharpe:.4f}. {quality} "
        f"The Sharpe ratio answers: 'How many % of return do I earn above the risk-free rate "
        f"for every 1% of volatility I tolerate?' Higher is better. "
        f"Unlike CV (which uses total return), Sharpe uses the EXCESS return above the risk-free rate "
        f"— it explicitly recognises that a rational investor always has the option "
        f"to earn the risk-free rate without ANY risk."
    )
    return {
        "asset_name": asset_name,
        "expected_return_pct": round(expected_return * 100, 6),
        "risk_free_rate_pct": round(risk_free_rate * 100, 6),
        "market_premium_pct": round(market_premium * 100, 6),
        "std_dev_pct": round(std_dev * 100, 6),
        "sharpe_ratio": round(sharpe, 6),
        "quality_label": quality,
        "explanation": explanation,
    }


# ─── 16. Multi-Asset Comparison (CV + Sharpe) ────────────────────────────

def compare_assets(
    assets: list[dict],  # [{"name": str, "return": float, "std_dev": float}]
    risk_free_rate: float = 0.04,
) -> dict:
    """
    Ranks assets by both Sharpe ratio and CV.
    assets: list of dicts with keys 'name', 'return' (decimal), 'std_dev' (decimal).
    """
    if not assets:
        raise ValueError("assets list cannot be empty.")

    results = []
    for a in assets:
        name = a.get("name", "Unknown")
        r = float(a["return"])
        sd = float(a["std_dev"])
        cv = sd / r if r != 0 else float("inf")
        mp = r - risk_free_rate
        sharpe = mp / sd if sd > 0 else float("-inf")
        results.append({
            "name": name,
            "return_pct": round(r * 100, 4),
            "std_dev_pct": round(sd * 100, 4),
            "cv": round(cv, 6),
            "market_premium_pct": round(mp * 100, 4),
            "sharpe_ratio": round(sharpe, 6),
        })

    # Rankings
    by_sharpe = sorted(results, key=lambda x: x["sharpe_ratio"], reverse=True)
    by_cv = sorted(results, key=lambda x: x["cv"])

    for i, a in enumerate(by_sharpe):
        a["sharpe_rank"] = i + 1
    for i, a in enumerate(by_cv):
        a["cv_rank"] = i + 1

    best_sharpe = by_sharpe[0]["name"]
    best_cv = by_cv[0]["name"]

    explanation = (
        f"Comparing {len(assets)} assets at risk-free rate of {risk_free_rate*100:.2f}%. "
        f"Best by Sharpe (most return per unit of risk above risk-free): {best_sharpe}. "
        f"Best by CV (least volatility per unit of total return): {best_cv}. "
        f"Sharpe and CV will usually agree, but they differ when assets have very different "
        f"relationships between return and the risk-free rate."
    )
    return {
        "risk_free_rate_pct": round(risk_free_rate * 100, 4),
        "assets": results,
        "sharpe_ranking": [a["name"] for a in by_sharpe],
        "cv_ranking": [a["name"] for a in by_cv],
        "best_by_sharpe": best_sharpe,
        "best_by_cv": best_cv,
        "explanation": explanation,
    }


# ═══════════════════════════════════════════════════════════════════════════
# ─── LESSON 4 ─── MODELLING PERFORMANCE ─────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

# ─── 17. Skewness ────────────────────────────────────────────────────────

def skewness_analysis(returns: list[float]) -> dict:
    """
    Pearson's first skewness coefficient: skew = 3*(mean-median)/std
    Sample skewness (moment-based): (1/n * Σ(xi-x̄)^3) / (sample_std^3)
    """
    if len(returns) < 3:
        raise ValueError("Need at least 3 observations for meaningful skewness.")

    n = len(returns)
    mu = _mean(returns)
    std = math.sqrt(_variance(returns))

    sorted_r = sorted(returns)
    mid = n // 2
    if n % 2 == 0:
        median = (sorted_r[mid - 1] + sorted_r[mid]) / 2
    else:
        median = sorted_r[mid]

    # Pearson
    pearson_skew = 3 * (mu - median) / std if std > 0 else 0.0

    # Sample moment skewness
    m3 = sum((x - mu) ** 3 for x in returns) / n
    m2 = sum((x - mu) ** 2 for x in returns) / (n - 1)
    sample_skew = m3 / (m2 ** 1.5) if m2 > 0 else 0.0

    if abs(sample_skew) < 0.5:
        skew_label = "APPROXIMATELY SYMMETRIC – normal distribution may be appropriate."
        risk_note = "Standard deviation is a reasonable risk measure here."
    elif sample_skew < -0.5:
        skew_label = f"NEGATIVELY SKEWED ({sample_skew:.4f}) – long left tail (large losses possible)."
        risk_note = (
            "⚠️ Std deviation UNDERSTATES downside risk. Fat left tail means rare but severe losses. "
            "Using a normal distribution here would dangerously underestimate worst-case scenarios."
        )
    else:
        skew_label = f"POSITIVELY SKEWED ({sample_skew:.4f}) – long right tail (large gains possible)."
        risk_note = (
            "Std deviation UNDERSTATES upside potential. Distribution has asymmetric large gains. "
            "This is more favourable for investors but still non-normal."
        )

    explanation = (
        f"n = {n} returns. Mean = {mu*100:.4f}%. Median = {median*100:.4f}%. Std = {std*100:.4f}%. "
        f"Pearson skewness = {pearson_skew:.4f}. Sample moment skewness = {sample_skew:.4f}. "
        f"Result: {skew_label} {risk_note} "
        f"Real equity markets are typically NEGATIVELY skewed: calm gains punctuated by "
        f"sharp crashes (think 2008, COVID March 2020). This is why normal distribution "
        f"models underestimate financial tail risk."
    )
    return {
        "n_observations": n,
        "mean_pct": round(mu * 100, 6),
        "median_pct": round(median * 100, 6),
        "std_dev_pct": round(std * 100, 6),
        "pearson_skewness": round(pearson_skew, 6),
        "sample_moment_skewness": round(sample_skew, 6),
        "skewness_label": skew_label,
        "risk_implication": risk_note,
        "is_approximately_symmetric": abs(sample_skew) < 0.5,
        "explanation": explanation,
    }


# ─── 18. Kurtosis & Excess Kurtosis ──────────────────────────────────────

def kurtosis_analysis(returns: list[float]) -> dict:
    """
    Sample kurtosis = (1/n * Σ(xi-x̄)^4) / ((1/(n-1) * Σ(xi-x̄)^2)^2)
    Excess kurtosis = kurtosis - 3
    (Normal distribution has kurtosis ≈ 3, excess kurtosis ≈ 0)
    """
    if len(returns) < 4:
        raise ValueError("Need at least 4 observations for kurtosis.")

    n = len(returns)
    mu = _mean(returns)
    m4 = sum((x - mu) ** 4 for x in returns) / n
    m2_sample = sum((x - mu) ** 2 for x in returns) / (n - 1)
    kurt = m4 / (m2_sample ** 2) if m2_sample > 0 else 0.0
    excess_kurt = kurt - 3.0

    if abs(excess_kurt) <= 0.5:
        kurt_label = "MESOKURTIC (near normal) – tails are roughly as expected for a normal distribution."
        normal_ok = True
    elif excess_kurt > 0.5:
        kurt_label = (
            f"LEPTOKURTIC (fat tails, excess kurtosis = {excess_kurt:.4f}). "
            f"More extreme returns than a normal predicts — higher crash/spike risk."
        )
        normal_ok = False
    else:
        kurt_label = (
            f"PLATYKURTIC (thin tails, excess kurtosis = {excess_kurt:.4f}). "
            f"Fewer extreme events than normal — more benign distribution."
        )
        normal_ok = True

    std = math.sqrt(_variance(returns))
    vol_of_vol_signal = "HIGH" if abs(excess_kurt) > 5 else ("MODERATE" if abs(excess_kurt) > 2 else "LOW")

    explanation = (
        f"n = {n} returns. "
        f"Sample kurtosis = {kurt:.4f}. Excess kurtosis = {excess_kurt:.4f}. "
        f"Result: {kurt_label} "
        f"'Vol of vol' signal: {vol_of_vol_signal}. "
        f"Normal distribution has excess kurtosis = 0. Positive excess kurtosis means "
        f"the tails are FATTER than normal — the standard deviation is an unreliable measure "
        f"of risk because extreme events are more common than the normal predicts. "
        f"Most financial return series are leptokurtic (fat-tailed). "
        f"Excess kurtosis > 5–7 is a strong signal of a non-Gaussian distribution."
    )
    return {
        "n_observations": n,
        "kurtosis": round(kurt, 6),
        "excess_kurtosis": round(excess_kurt, 6),
        "kurtosis_label": kurt_label,
        "is_approximately_normal": normal_ok,
        "vol_of_vol_signal": vol_of_vol_signal,
        "std_dev_reliability": "LOW – use robust measures" if not normal_ok else "ACCEPTABLE under normality",
        "explanation": explanation,
    }


# ─── 19. Full Distribution Profile (skew + kurtosis combined) ────────────

def distribution_profile(returns: list[float]) -> dict:
    """
    One-call combined normality assessment: returns basic stats,
    skewness, excess kurtosis, and an overall normality signal.
    """
    if len(returns) < 4:
        raise ValueError("Need at least 4 observations.")

    stats = return_statistics(returns)
    skew = skewness_analysis(returns)
    kurt = kurtosis_analysis(returns)

    skew_ok = skew["is_approximately_symmetric"]
    kurt_ok = kurt["is_approximately_normal"]

    if skew_ok and kurt_ok:
        normality = "LIKELY NORMAL ✅"
        normality_note = (
            "Both skewness and excess kurtosis are within acceptable bounds. "
            "The normal distribution is a reasonable model. "
            "Mean and std dev reliably estimate percentiles and probabilities."
        )
    elif skew_ok:
        normality = "SYMMETRIC BUT FAT-TAILED ⚠️"
        normality_note = (
            "Symmetry is fine but excess kurtosis indicates fat tails. "
            "Consider Student's t-distribution for better tail modelling. "
            "Std dev underestimates extreme-event probability."
        )
    elif kurt_ok:
        normality = "SKEWED BUT NORMAL TAILS ⚠️"
        normality_note = (
            "Skewness suggests the distribution is asymmetric. "
            "Consider skew-normal or log-normal distribution. "
            "Std dev underestimates downside risk."
        )
    else:
        normality = "NON-NORMAL ❌"
        normality_note = (
            "Both skewness and fat tails detected. Normal distribution is inappropriate. "
            "Consider Student's t, skew-t, or non-parametric methods. "
            "Risk estimates based on std dev alone will be dangerously inaccurate."
        )

    return {
        "n_observations": stats["n_observations"],
        "mean_return_pct": stats["mean_return_pct"],
        "std_dev_pct": stats["std_dev_pct"],
        "min_return_pct": stats["min_return_pct"],
        "max_return_pct": stats["max_return_pct"],
        "sample_skewness": skew["sample_moment_skewness"],
        "excess_kurtosis": kurt["excess_kurtosis"],
        "normality_verdict": normality,
        "normality_note": normality_note,
        "band_68_low_pct": stats["band_68_low_pct"],
        "band_68_high_pct": stats["band_68_high_pct"],
        "band_95_low_pct": stats["band_95_low_pct"],
        "band_95_high_pct": stats["band_95_high_pct"],
        "skewness_detail": skew["skewness_label"],
        "kurtosis_detail": kurt["kurtosis_label"],
    }


# ─── 20. Lognormal Price Path Simulator ──────────────────────────────────

def lognormal_price_path(
    initial_price: float,
    mu_annual: float,
    sigma_annual: float,
    n_periods: int,
    periods_per_year: float = 252.0,
) -> list[dict]:
    """
    Simulates a deterministic expected lognormal price path.
    E[S_t] = S_0 * exp(mu * t)  (expected path, not a random simulation)
    This illustrates why log-normally distributed prices imply normally distributed log returns.
    """
    if initial_price <= 0:
        raise ValueError("initial_price must be positive.")

    mu_period = mu_annual / periods_per_year
    sigma_period = sigma_annual / math.sqrt(periods_per_year)
    path = []
    for t in range(n_periods + 1):
        expected_price = initial_price * math.exp(mu_annual * t / periods_per_year)
        upper_1sd = initial_price * math.exp((mu_annual + sigma_annual) * t / periods_per_year)
        lower_1sd = initial_price * math.exp((mu_annual - sigma_annual) * t / periods_per_year)
        path.append({
            "period": t,
            "time_years": round(t / periods_per_year, 4),
            "expected_price": round(expected_price, 4),
            "upper_1sd_band": round(upper_1sd, 4),
            "lower_1sd_band": round(lower_1sd, 4),
        })
    return path