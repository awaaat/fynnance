import { useState, useEffect, useCallback } from 'react';

// ─── Utility helpers ────────────────────────────────────────────────────────

function fmt(n, decimals = 2) {
  if (n == null || isNaN(n)) return '--';
  return Number(n).toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}
function fmtPct(n, decimals = 2) {
  if (n == null || isNaN(n)) return '--';
  return `${fmt(n, decimals)}%`;
}
function fmtCurrency(n, compact = false) {
  if (n == null || isNaN(n)) return '--';
  if (compact && Math.abs(n) >= 1_000_000) return `$${fmt(n / 1_000_000, 2)}M`;
  if (compact && Math.abs(n) >= 1_000) return `$${fmt(n / 1_000, 1)}K`;
  return `$${fmt(n, 2)}`;
}

// ─── Calculator engine ──────────────────────────────────────────────────────

const calcEngine = {
  simpleInterest({ principal, rate, years }) {
    const r = rate / 100;
    const interest = principal * r * years;
    const future_value = principal + interest;
    const schedule = Array.from({ length: Math.ceil(years) + 1 }, (_, t) => ({
      year: t, value: principal * (1 + r * t),
    }));
    return { principal, rate, years, interest, future_value, schedule };
  },
  compoundInterest({ principal, rate, years }) {
    const r = rate / 100;
    const future_value = principal * Math.pow(1 + r, years);
    const interest = future_value - principal;
    const schedule = Array.from({ length: Math.ceil(years) + 1 }, (_, t) => ({
      year: t, value: principal * Math.pow(1 + r, t),
    }));
    return { principal, rate, years, interest, future_value, schedule };
  },
  futureValue({ present_value, rate, years }) {
    const r = rate / 100;
    return { present_value, rate, years, future_value: present_value * Math.pow(1 + r, years) };
  },
  presentValue({ future_value, rate, years }) {
    const r = rate / 100;
    return { future_value, rate, years, present_value: future_value / Math.pow(1 + r, years) };
  },
  impliedRate({ present_value, future_value, years }) {
    const rate = (Math.pow(future_value / present_value, 1 / years) - 1) * 100;
    return { present_value, future_value, years, implied_rate_pct: rate };
  },
  continuousCompounding({ principal, rate, years }) {
    const r = rate / 100;
    const future_value = principal * Math.exp(r * years);
    const annualFV = principal * Math.pow(1 + r, years);
    const schedule = Array.from({ length: Math.ceil(years) + 1 }, (_, t) => ({
      year: t, value: principal * Math.exp(r * t),
    }));
    return { principal, rate, years, future_value, annualFV, schedule };
  },
  timeToDouble({ rate }) {
    const r = rate / 100;
    return { rate, years_to_double: Math.log(2) / r, years_rule72: 72 / rate };
  },
  compoundingConversion({ rate, freq_from, freq_to }) {
    const r = rate / 100;
    const r_q = freq_to * (Math.pow(1 + r / freq_from, freq_from / freq_to) - 1);
    const ear = Math.pow(1 + r / freq_from, freq_from) - 1;
    return { rate, freq_from, freq_to, nominal_rate_converted_pct: r_q * 100, effective_annual_rate_pct: ear * 100 };
  },
  forwardRate({ spot_rate_s, maturity_s, spot_rate_t, maturity_t }) {
    const rs = spot_rate_s / 100, rt = spot_rate_t / 100;
    const tenor = maturity_t - maturity_s;
    const fwd = Math.pow(Math.pow(1 + rt, maturity_t) / Math.pow(1 + rs, maturity_s), 1 / tenor) - 1;
    return { spot_rate_s, maturity_s, spot_rate_t, maturity_t, forward_tenor: tenor, forward_rate_pct: fwd * 100, curve_slope: spot_rate_t - spot_rate_s };
  },
  fisherEquation({ nominal_rate, inflation_rate }) {
    const rn = nominal_rate / 100, pi = inflation_rate / 100;
    const real_exact = (1 + rn) / (1 + pi) - 1;
    return { nominal_rate, inflation_rate, real_rate_exact_pct: real_exact * 100, real_rate_approx_pct: (rn - pi) * 100, inflation_drag: nominal_rate - real_exact * 100 };
  },
  retirement({ target_amount, discount_rate, investment_return, years }) {
    const dr = discount_rate / 100, ir = investment_return / 100;
    const fv_target = target_amount * Math.pow(1 + dr, years);
    const annuity_factor = ((1 + ir) * (Math.pow(1 + ir, years) - 1)) / ir;
    const annual_contribution = fv_target / annuity_factor;
    const total_contributions = annual_contribution * years;
    return {
      target_amount, discount_rate, investment_return, years,
      future_value_needed: fv_target, annual_contribution,
      monthly_contribution: annual_contribution / 12,
      annuity_factor, total_contributions,
      growth_from_returns: fv_target - total_contributions,
      return_multiple: fv_target / total_contributions,
    };
  },

  // ── Lesson 3: Bond & Short Selling tools ────────────────────────────────

  bondPriceAnnual({ face_value, coupon_rate, years, discount_rate }) {
    const c = face_value * (coupon_rate / 100);
    const r = discount_rate / 100;
    let price = 0;
    const cash_flows = [];
    for (let t = 1; t <= years; t++) {
      const cf = t < years ? c : c + face_value;
      const df = 1 / Math.pow(1 + r, t);
      price += cf * df;
      cash_flows.push({ year: t, cash_flow: cf, discount_factor: df, present_value: cf * df });
    }
    return {
      face_value, coupon_rate, discount_rate, years,
      annual_coupon: c, bond_price: price,
      par_diff: price - face_value,
      par_status: price > face_value ? 'above_par' : price < face_value ? 'below_par' : 'at_par',
      cash_flows,
      schedule: cash_flows.map(cf => ({ year: cf.year, value: cf.present_value })),
    };
  },

  yieldToMaturity({ market_price, face_value, coupon_rate, years, frequency }) {
    const freq = frequency || 1;
    const calcPrice = (ytm) => {
      const n = years * freq;
      const periodRate = ytm / freq;
      const periodCoupon = face_value * (coupon_rate / 100) / freq;
      let p = 0;
      for (let j = 1; j <= n; j++) {
        const cf = j < n ? periodCoupon : periodCoupon + face_value;
        p += cf / Math.pow(1 + periodRate, j);
      }
      return p;
    };
    let lo = 0.000001, hi = 1.0;
    for (let i = 0; i < 1000; i++) {
      const mid = (lo + hi) / 2;
      if (calcPrice(mid) > market_price) lo = mid; else hi = mid;
      if (hi - lo < 1e-8) break;
    }
    const ytm = (lo + hi) / 2;
    const par_diff = market_price - face_value;
    return {
      market_price, face_value, coupon_rate, years, frequency: freq,
      ytm_pct: ytm * 100,
      coupon_rate_pct: coupon_rate,
      price_vs_par: par_diff,
      trading_status: market_price > face_value ? 'above_par' : market_price < face_value ? 'below_par' : 'at_par',
    };
  },

  zeroCouponYield({ face_value, market_price, years }) {
    const ytm = (Math.pow(face_value / market_price, 1 / years) - 1) * 100;
    const discount = face_value - market_price;
    return { face_value, market_price, years, zero_coupon_yield_pct: ytm, discount_amount: discount, discount_pct: (discount / face_value) * 100 };
  },

  creditSpread({ risky_yield, risk_free_yield }) {
    const spread = risky_yield - risk_free_yield;
    return {
      risky_yield, risk_free_yield,
      credit_spread_pct: spread,
      credit_spread_bps: spread * 100,
      risk_premium_label: spread > 3 ? 'High Risk' : spread > 1 ? 'Moderate Risk' : 'Investment Grade',
    };
  },

  bidAskSpread({ ask_price, bid_price }) {
    const spread = ask_price - bid_price;
    const mid = (ask_price + bid_price) / 2;
    return { ask_price, bid_price, mid_price: mid, spread, spread_pct: (spread / mid) * 100 };
  },

  shortSalePnL({ shares, borrow_price, short_price, cover_price, borrow_rate, holding_years }) {
    const borrowed_value = shares * borrow_price;
    const proceeds = shares * short_price;
    const cover_cost = shares * cover_price;
    const gross_pnl = proceeds - cover_cost;
    const financing_cost = borrowed_value * (Math.pow(1 + borrow_rate / 100, holding_years) - 1);
    const net_pnl = gross_pnl - financing_cost;
    const price_drop_pct = ((short_price - cover_price) / short_price) * 100;
    return {
      shares, borrow_price, short_price, cover_price, borrow_rate, holding_years,
      borrowed_value, short_proceeds: proceeds, cover_cost,
      gross_pnl, financing_cost, net_pnl,
      price_drop_pct,
      profitable: net_pnl > 0,
      return_on_borrowed: (net_pnl / borrowed_value) * 100,
    };
  },

  shortInterestRatio({ shares_shorted, public_float }) {
    const ratio = (shares_shorted / public_float) * 100;
    return {
      shares_shorted, public_float,
      short_interest_ratio_pct: ratio,
      exceeds_float: shares_shorted > public_float,
      squeeze_risk: ratio > 20 ? 'HIGH' : ratio > 10 ? 'ELEVATED' : 'NORMAL',
    };
  },
};

// ─── Insights engine ────────────────────────────────────────────────────────

function buildInsights(calcId, inputs, result) {
  if (!result) return [];
  switch (calcId) {
    case 'simpleInterest': {
      const { principal, interest, future_value, rate, years } = result;
      const totalReturnPct = (interest / principal) * 100;
      const annualEarning = interest / years;
      const compoundFV = principal * Math.pow(1 + rate / 100, years);
      const missedGrowth = compoundFV - future_value;
      return [
        {
          label: 'Your money in plain numbers',
          tone: 'neutral',
          text: `You put in ${fmtCurrency(principal)} and walk away with ${fmtCurrency(future_value)} after ${years} years. That is a gain of ${fmtCurrency(interest)}, which works out to exactly ${fmtCurrency(annualEarning)} per year, every year, no more and no less. Your total return is ${fmtPct(totalReturnPct, 1)} on the original amount.`,
        },
        {
          label: 'What you are leaving on the table',
          tone: 'warn',
          text: `With simple interest, last year's earnings do not earn anything this year. If instead your ${fmtCurrency(interest)} in interest had itself been earning ${fmtPct(rate, 1)}, you would end up with ${fmtCurrency(compoundFV)} instead of ${fmtCurrency(future_value)}. That gap of ${fmtCurrency(missedGrowth)} is the cost of not compounding. Over time this gap widens every single year.`,
        },
      ];
    }
    case 'compoundInterest': {
      const { principal, interest, future_value, years, rate } = result;
      const multiplier = future_value / principal;
      const halfwayValue = principal * Math.pow(1 + rate / 100, years / 2);
      const firstHalf = halfwayValue - principal;
      const secondHalf = future_value - halfwayValue;
      const doubleYears = Math.log(2) / Math.log(1 + rate / 100);
      return [
        {
          label: 'Where the real growth happens',
          tone: 'positive',
          text: `Your ${fmtCurrency(principal)} grows ${fmt(multiplier, 1)} times to reach ${fmtCurrency(future_value)}. Here is something surprising: in the first ${fmt(years / 2, 0)} years your balance grew by ${fmtCurrency(firstHalf)}, but in the second ${fmt(years / 2, 0)} years it grew by ${fmtCurrency(secondHalf)}. The second half produced ${fmtPct((secondHalf / firstHalf - 1) * 100, 0)} more growth than the first, even though the rate never changed. That is compounding doing its job.`,
        },
        {
          label: 'How many times your money doubles',
          tone: 'info',
          text: `At ${fmtPct(rate, 1)}, your money doubles roughly every ${fmt(doubleYears, 1)} years. Across ${years} years, it goes through about ${fmt(years / doubleYears, 1)} doubling cycles. Starting just ${fmt(doubleYears, 0)} years earlier would not add a little bit more, it would double your final balance entirely. That is why starting early matters so much more than any other variable.`,
        },
      ];
    }
    case 'futureValue': {
      const { present_value, rate, years, future_value } = result;
      const simpleFV = present_value * (1 + (rate / 100) * years);
      const compoundingBonus = future_value - simpleFV;
      const rateLabel = rate < 4 ? 'conservative, similar to a savings account or short bonds'
        : rate < 8 ? 'moderate, achievable with a diversified stock and bond portfolio'
        : rate < 12 ? 'optimistic, requires significant equity exposure'
        : 'aggressive, beyond what most diversified portfolios sustain long-term';
      return [
        {
          label: 'What this lump sum becomes',
          tone: 'neutral',
          text: `${fmtCurrency(present_value)} invested today at ${fmtPct(rate, 1)} per year will grow to ${fmtCurrency(future_value)} in ${years} years. Of that final amount, ${fmtCurrency(compoundingBonus)} comes purely from interest earning interest over time. The earlier you invest, the larger that compounding bonus becomes.`,
        },
        {
          label: 'Is your rate assumption realistic?',
          tone: 'info',
          text: `A ${fmtPct(rate, 1)} return assumption is ${rateLabel}. The rate you choose is the most powerful variable in this calculation. At 5% your ${fmtCurrency(present_value)} becomes ${fmtCurrency(present_value * Math.pow(1.05, years))}. At 10% it becomes ${fmtCurrency(present_value * Math.pow(1.10, years))}. That difference of ${fmtCurrency(present_value * Math.pow(1.10, years) - present_value * Math.pow(1.05, years))} comes from a single percentage point over ${years} years.`,
        },
      ];
    }
    case 'presentValue': {
      const { future_value, rate, years, present_value } = result;
      const discountPct = ((future_value - present_value) / future_value) * 100;
      const pv3 = future_value / Math.pow(1.03, years);
      const pv10 = future_value / Math.pow(1.10, years);
      return [
        {
          label: 'Why the future amount is worth less today',
          tone: 'neutral',
          text: `${fmtCurrency(future_value)} received in ${years} years is only worth ${fmtCurrency(present_value)} in today's money. That is a discount of ${fmtPct(discountPct, 1)}. The reason: if you had ${fmtCurrency(present_value)} right now and invested it at ${fmtPct(rate, 1)}, you would arrive at exactly ${fmtCurrency(future_value)} in ${years} years. They are mathematically identical.`,
        },
        {
          label: 'How sensitive this is to your discount rate',
          tone: 'warn',
          text: `At 3%, that same ${fmtCurrency(future_value)} is worth ${fmtCurrency(pv3)} today. At 10%, it collapses to ${fmtCurrency(pv10)}. The difference between those two estimates is ${fmtCurrency(pv3 - pv10)}. This is why the discount rate is the single most debated number in finance: a small change in it swings valuations dramatically.`,
        },
      ];
    }
    case 'impliedRate': {
      const { present_value, future_value, years, implied_rate_pct } = result;
      const totalReturn = ((future_value - present_value) / present_value) * 100;
      const rateContext = implied_rate_pct > 15 ? 'extremely high, typical of early-stage ventures or distressed assets with significant risk'
        : implied_rate_pct > 10 ? 'high, consistent with equity-heavy or concentrated positions'
        : implied_rate_pct > 6 ? 'solid, in line with a well-managed diversified portfolio'
        : implied_rate_pct > 2 ? 'modest, similar to what bonds or conservative allocations offer'
        : 'very low, possibly below inflation after taxes and fees';
      return [
        {
          label: 'The real annual return buried in these numbers',
          tone: implied_rate_pct > 10 ? 'positive' : implied_rate_pct > 4 ? 'neutral' : 'warn',
          text: `Going from ${fmtCurrency(present_value)} to ${fmtCurrency(future_value)} over ${years} years looks like a ${fmtPct(totalReturn, 1)} total gain. But the correct way to measure any investment is its annualised rate, which here is ${fmtPct(implied_rate_pct, 2)} per year. That rate is ${rateContext}. Without this calculation, headline total returns can make poor investments look attractive simply because of a long time horizon.`,
        },
        {
          label: 'Use this to compare any two investments fairly',
          tone: 'info',
          text: `Comparing a ${fmtPct(totalReturn, 0)} gain over ${years} years against a different investment's ${fmtPct(totalReturn * 0.7, 0)} gain over ${Math.round(years * 0.6)} years is meaningless without annualising both. The implied rate does that automatically. Apply this to real estate appreciation, private equity, or any asset where you only know entry and exit prices.`,
        },
      ];
    }
    case 'continuousCompounding': {
      const { principal, rate, years, future_value, annualFV } = result;
      const premium = future_value - annualFV;
      return [
        {
          label: 'The theoretical ceiling of compounding',
          tone: 'neutral',
          text: `At ${fmtPct(rate, 1)}, annual compounding gives you ${fmtCurrency(annualFV)}. Compounding continuously, meaning every instant of every day, gives you ${fmtCurrency(future_value)}. The difference is ${fmtCurrency(premium)}. In practical savings terms that premium is tiny. But in options pricing, risk modelling, and theoretical finance, this is the foundation everything is built on.`,
        },
        {
          label: 'When this actually matters in practice',
          tone: 'info',
          text: `Continuous compounding uses Euler's number (2.71828...) and appears in the Black-Scholes option pricing formula, bond duration calculations, and logarithmic return computations. If someone quotes a rate as "continuously compounded", it is not interchangeable with a standard annual rate. At ${fmtPct(rate, 1)}, the continuously compounded equivalent of annual compounding is actually ${fmtPct((Math.log(1 + rate / 100)) * 100, 4)}.`,
        },
      ];
    }
    case 'timeToDouble': {
      const { rate, years_to_double, years_rule72 } = result;
      const cycles30 = 30 / years_to_double;
      return [
        {
          label: 'Exactly how long until your money doubles',
          tone: 'neutral',
          text: `At ${fmtPct(rate, 1)} per year, your money doubles every ${fmt(years_to_double, 2)} years. The classic Rule of 72 estimates ${fmt(years_rule72, 1)} years, which is off by only ${fmt(Math.abs(years_rule72 - years_to_double), 2)} years. Over a 30-year horizon, your money doubles ${fmt(cycles30, 1)} times, growing your original investment to ${fmt(Math.pow(2, cycles30), 1)} times its starting value.`,
        },
        {
          label: 'A one percent difference changes everything',
          tone: 'highlight',
          text: `At ${fmtPct(rate - 1, 1)}, doubling takes ${fmt(Math.log(2) / Math.log(1 + (rate - 1) / 100), 1)} years. At ${fmtPct(rate + 1, 1)}, only ${fmt(Math.log(2) / Math.log(1 + (rate + 1) / 100), 1)} years. That one extra percent shaves ${fmt(Math.log(2) / Math.log(1 + (rate - 1) / 100) - Math.log(2) / Math.log(1 + (rate + 1) / 100), 1)} years off your doubling time. Paid a 1% annual fee on a fund? That fee alone is costing you years of wealth accumulation.`,
        },
      ];
    }
    case 'compoundingConversion': {
      const { rate, freq_from, freq_to, nominal_rate_converted_pct, effective_annual_rate_pct } = result;
      const FREQ_LABELS = { 1: 'annually', 2: 'semi-annually', 4: 'quarterly', 12: 'monthly', 52: 'weekly', 365: 'daily' };
      const earDiff = effective_annual_rate_pct - rate;
      return [
        {
          label: 'The same rate, two different realities',
          tone: 'neutral',
          text: `${fmtPct(rate, 2)} compounded ${FREQ_LABELS[freq_from] || freq_from + 'x/year'} is equivalent to ${fmtPct(nominal_rate_converted_pct, 4)} compounded ${FREQ_LABELS[freq_to] || freq_to + 'x/year'}. Both earn you the same money at year's end, but the nominal numbers look different. The true cost or benefit of the rate, stripped of compounding games, is the Effective Annual Rate: ${fmtPct(effective_annual_rate_pct, 4)}.`,
        },
        {
          label: 'How banks and lenders use this against you',
          tone: 'warn',
          text: `Banks advertise mortgage rates as APR (a nominal rate, which looks smaller). They advertise savings accounts as APY (the EAR, which looks bigger). Both use this exact conversion. The EAR is ${fmtPct(Math.abs(earDiff), 4)} ${earDiff > 0 ? 'higher' : 'lower'} than the stated nominal rate. Always convert everything to EAR before comparing any two financial products.`,
        },
      ];
    }
    case 'forwardRate': {
      const { spot_rate_s, maturity_s, maturity_t, forward_tenor, forward_rate_pct, curve_slope } = result;
      const curveShape = curve_slope > 0.5 ? 'steeply upward-sloping' : curve_slope > 0 ? 'gently upward-sloping' : curve_slope < -0.5 ? 'clearly inverted' : 'nearly flat';
      const curveMsg = curve_slope < 0
        ? 'An inverted yield curve has historically preceded recessions. Markets are pricing in future rate cuts, signalling that they expect economic conditions to worsen before they improve.'
        : curve_slope < 0.3
        ? 'A flat curve suggests the market sees little difference between short-term and long-term risk, often seen near turning points in monetary policy.'
        : 'A normal upward-sloping curve reflects lenders demanding more for longer commitments, the standard condition in a growing economy.';
      return [
        {
          label: 'What this forward rate actually represents',
          tone: 'neutral',
          text: `Given a ${fmtPct(spot_rate_s, 2)} rate today for ${maturity_s} years and a longer rate for ${maturity_t} years, the market is implying a ${fmtPct(forward_rate_pct, 3)} rate for the ${forward_tenor}-year period that starts ${maturity_s} years from now. This is not a forecast. It is the rate at which no one can earn free money by switching between the two maturities.`,
        },
        {
          label: 'What the yield curve shape is telling you',
          tone: 'info',
          text: `Your curve between these two maturities is ${curveShape}. ${curveMsg} The forward rate you just calculated is the market's embedded bet about what rates will look like in that future window.`,
        },
      ];
    }
    case 'fisherEquation': {
      const { nominal_rate, inflation_rate, real_rate_exact_pct } = result;
      const realRound = Math.round(real_rate_exact_pct * 10) / 10;
      const verdict = realRound < 0 ? 'Your money is losing purchasing power even while earning a positive nominal return. This is called a negative real rate and it is very common during high-inflation periods.'
        : realRound < 1 ? 'You are barely ahead of inflation. After taxes, you are likely falling behind in real terms.'
        : realRound < 3 ? 'A modest real return. You are growing wealth slowly in real terms.'
        : 'A healthy real return. You are meaningfully ahead of inflation.';
      return [
        {
          label: 'What you are actually earning after inflation',
          tone: real_rate_exact_pct < 1 ? 'warn' : 'neutral',
          text: `A ${fmtPct(nominal_rate, 2)} nominal return during ${fmtPct(inflation_rate, 2)} inflation does not mean you are ${fmtPct(nominal_rate - inflation_rate, 2)} better off. The exact real return is ${fmtPct(real_rate_exact_pct, 3)} per year. ${verdict} Inflation quietly eats ${fmtPct(inflation_rate, 2)} of every nominal percentage point you earn.`,
        },
        {
          label: 'Why the simple subtraction is wrong',
          tone: 'info',
          text: `Most people subtract inflation from the nominal rate and call it a real return. That approximation gives ${fmtPct(nominal_rate - inflation_rate, 3)}, but the exact Fisher formula gives ${fmtPct(real_rate_exact_pct, 3)}, a difference of ${fmtPct(Math.abs(real_rate_exact_pct - (nominal_rate - inflation_rate)), 4)}. That gap seems small annually but compounds into serious planning errors over decades. Retirement projections that ignore this systematically overstate outcomes.`,
        },
      ];
    }
    case 'retirement': {
      const { target_amount, annual_contribution, total_contributions, growth_from_returns, future_value_needed, discount_rate, years, return_multiple } = result;
      const marketShare = (growth_from_returns / future_value_needed) * 100;
      const waitPenalty = annual_contribution * 5 * Math.pow(1 + inputs.investment_return / 100, years - 5) - annual_contribution * 5;
      return [
        {
          label: 'The actual number you need to save',
          tone: 'neutral',
          text: `To have ${fmtCurrency(target_amount)} in today's money at retirement, you need ${fmtCurrency(future_value_needed)} in nominal terms, because inflation at ${fmtPct(discount_rate, 1)} erodes purchasing power over ${years} years. That requires saving ${fmtCurrency(annual_contribution)} per year, or ${fmtCurrency(annual_contribution / 12)} per month. Your total out-of-pocket over ${years} years is ${fmtCurrency(total_contributions)}.`,
        },
        {
          label: 'Your investment returns do most of the heavy lifting',
          tone: 'positive',
          text: `Of your ${fmtCurrency(future_value_needed)} retirement balance, ${fmtPct(marketShare, 0)} (${fmtCurrency(growth_from_returns)}) comes from investment growth, not your contributions. Every dollar you put in turns into ${fmt(return_multiple, 1)} dollars by retirement. Waiting just 5 more years to start would cost you roughly ${fmtCurrency(waitPenalty)} in compounded growth from those early contributions alone.`,
        },
      ];
    }

    // ── Lesson 3 insights ────────────────────────────────────────────────

    case 'bondPriceAnnual': {
      const { face_value, coupon_rate, discount_rate, bond_price, par_diff, par_status, annual_coupon, years } = result;
      const parWord = par_status === 'below_par' ? 'below' : par_status === 'above_par' ? 'above' : 'at';
      const parExplain = par_status === 'below_par'
        ? `Your bond pays ${fmtPct(coupon_rate, 2)}, but the market currently demands ${fmtPct(discount_rate, 2)}. No one will pay full face value for a bond that pays less than what they can get elsewhere. So the price falls until the effective return equals the market rate.`
        : par_status === 'above_par'
        ? `Your bond pays ${fmtPct(coupon_rate, 2)}, which is higher than the current market rate of ${fmtPct(discount_rate, 2)}. Investors will pay a premium for above-market coupons, pushing the price above face value.`
        : `Your coupon rate matches the market rate exactly, so the bond trades at exactly its face value.`;
      return [
        {
          label: 'Why this bond trades ' + parWord + ' par',
          tone: par_status === 'below_par' ? 'warn' : par_status === 'above_par' ? 'positive' : 'neutral',
          text: `This bond prices at ${fmtCurrency(bond_price)}, which is ${fmtCurrency(Math.abs(par_diff))} ${parWord === 'below' ? 'less' : parWord === 'above' ? 'more' : 'equal to'} its face value of ${fmtCurrency(face_value)}. ${parExplain} This is the fundamental rule of bonds: when market rates rise, bond prices fall, and vice versa.`,
        },
        {
          label: 'Your annual income versus what you paid',
          tone: 'info',
          text: `The bond pays ${fmtCurrency(annual_coupon)} per year in coupon income. On the ${fmtCurrency(bond_price)} you actually paid, that works out to a current yield of ${fmtPct((annual_coupon / bond_price) * 100, 3)}, not the stated ${fmtPct(coupon_rate, 2)} coupon rate. Over ${years} years your total coupon income is ${fmtCurrency(annual_coupon * years)}, plus you receive the full ${fmtCurrency(face_value)} back at maturity.`,
        },
      ];
    }

    case 'yieldToMaturity': {
      const { market_price, face_value, coupon_rate, ytm_pct, trading_status } = result;
      const ytmVsCoupon = ytm_pct - coupon_rate;
      const direction = ytmVsCoupon > 0 ? 'higher than' : ytmVsCoupon < 0 ? 'lower than' : 'equal to';
      const tradeExplain = trading_status === 'below_par'
        ? `You are buying this bond at a discount of ${fmtCurrency(face_value - market_price)}. That discount is locked-in extra return you earn when the bond matures and pays back full face value. It pushes the YTM above the coupon rate.`
        : trading_status === 'above_par'
        ? `You are paying a premium of ${fmtCurrency(market_price - face_value)} above face value. You will receive less at maturity than you paid, which pulls the YTM below the coupon rate.`
        : `Trading at par: the YTM equals the coupon rate exactly.`;
      return [
        {
          label: 'The true return if you hold this bond to maturity',
          tone: 'neutral',
          text: `The coupon rate of ${fmtPct(coupon_rate, 2)} only tells you what the bond pays on its face value. The Yield to Maturity of ${fmtPct(ytm_pct, 3)} is what you actually earn on the ${fmtCurrency(market_price)} you pay today, held all the way to maturity. Your true return is ${direction} the stated coupon because of the price difference. ${tradeExplain}`,
        },
        {
          label: 'YTM is what you should use to compare bonds',
          tone: 'info',
          text: `Two bonds can have the same coupon rate but completely different YTMs if one trades at par and one trades at a discount. Never compare bonds by coupon alone. The YTM accounts for the purchase price, all coupon payments, and the face value repayment, making it the single correct number to use when deciding between bonds.`,
        },
      ];
    }

    case 'zeroCouponYield': {
      const { face_value, market_price, years, zero_coupon_yield_pct, discount_amount, discount_pct } = result;
      return [
        {
          label: 'How zero coupon bonds work',
          tone: 'neutral',
          text: `You pay ${fmtCurrency(market_price)} today and receive ${fmtCurrency(face_value)} in ${years} years. No interest payments along the way. Your entire return comes from that ${fmtCurrency(discount_amount)} discount, which is ${fmtPct(discount_pct, 1)} off face value. The implied annual return on that trade is ${fmtPct(zero_coupon_yield_pct, 3)}, which is the spot rate r(0,${years}) for this maturity.`,
        },
        {
          label: 'Why this rate matters beyond just this bond',
          tone: 'info',
          text: `Zero coupon bond yields are used to build the yield curve, because they represent pure time value with no reinvestment assumptions. When you buy a regular coupon bond, your actual return depends on what rate you can reinvest those coupons at. A zero coupon bond has no such uncertainty. That is why economists use them to extract clean spot rates from the market.`,
        },
      ];
    }

    case 'creditSpread': {
      const { risky_yield, risk_free_yield, credit_spread_pct, credit_spread_bps, risk_premium_label } = result;
      const spreadExplain = credit_spread_bps > 300 ? 'This is a wide spread, typical of high-yield (junk) bonds where investors are pricing in a meaningful probability of default.'
        : credit_spread_bps > 100 ? 'This is a moderate spread, typical of investment-grade corporate bonds with some credit risk.'
        : 'This is a tight spread, suggesting investors see the issuer as nearly as safe as the government.';
      return [
        {
          label: 'What this spread is actually paying you for',
          tone: credit_spread_bps > 200 ? 'warn' : 'neutral',
          text: `The risky bond yields ${fmtPct(risky_yield, 2)} while the equivalent government bond yields ${fmtPct(risk_free_yield, 2)}. The extra ${fmtPct(credit_spread_pct, 2)} (${fmt(credit_spread_bps, 0)} basis points) is the market's price for default risk. ${spreadExplain} That extra yield is not free money: if the issuer defaults, you could lose far more than ${fmtPct(credit_spread_pct, 2)} per year.`,
        },
        {
          label: 'The risk and reward trade-off in one number',
          tone: 'info',
          text: `This spread classifies the issuer as ${risk_premium_label}. Spreads widen when investors get nervous about a company or the economy, and tighten when confidence is high. Watching spread movements tells you more about credit market sentiment than almost any other single number.`,
        },
      ];
    }

    case 'bidAskSpread': {
      const { ask_price, bid_price, mid_price, spread, spread_pct } = result;
      return [
        {
          label: 'This is how market makers get paid',
          tone: 'neutral',
          text: `The dealer buys from you at ${fmtCurrency(bid_price)} and sells to someone else at ${fmtCurrency(ask_price)}, pocketing ${fmtCurrency(spread)} per unit. As a percentage of the fair mid-price of ${fmtCurrency(mid_price)}, that is ${fmtPct(spread_pct, 3)}. On a single transaction it looks trivial. Repeated thousands of times a day across millions of units, it is how investment banks generate billions.`,
        },
        {
          label: 'What a wide spread means for you as a trader',
          tone: 'warn',
          text: `Every time you buy at the ask and later sell at the bid, you start in the hole by ${fmtCurrency(spread)} per unit before the price has moved at all. A ${fmtPct(spread_pct, 3)} spread means the price must move in your favour by at least ${fmtPct(spread_pct, 3)} just to break even. In liquid markets like major stocks, spreads are fractions of a cent. In illiquid markets like small bonds or exotic derivatives, they can be several percent.`,
        },
      ];
    }

    case 'shortSalePnL': {
      const { short_price, cover_price, gross_pnl, financing_cost, net_pnl, borrowed_value, borrow_rate, holding_years, price_drop_pct, return_on_borrowed, profitable } = result;
      return [
        {
          label: profitable ? 'The trade made money, but not as much as it looks' : 'The trade lost money even though the price fell',
          tone: profitable ? 'positive' : 'critical',
          text: `The stock fell ${fmtPct(price_drop_pct, 2)} from ${fmtCurrency(short_price)} to ${fmtCurrency(cover_price)}, generating ${fmtCurrency(gross_pnl)} in gross profit. But borrowing ${fmtCurrency(borrowed_value)} worth of shares at ${fmtPct(borrow_rate, 2)} per year for ${fmt(holding_years, 2)} years cost ${fmtCurrency(financing_cost)} in financing. Net profit after that cost: ${fmtCurrency(net_pnl)}, a ${fmtPct(return_on_borrowed, 2)} return on the borrowed value.`,
        },
        {
          label: 'Why short selling is harder than it looks',
          tone: 'warn',
          text: `In a long position, the worst that can happen is you lose 100% of what you paid. In a short position, if the price goes up instead of down, there is no ceiling on your loss. The stock can double, triple, or rise ten times, and you must buy it back at whatever price the market demands. On top of that, financing costs accumulate every day you hold the position. The price must fall enough to cover both the spread and those financing costs before you actually profit.`,
        },
      ];
    }

    case 'shortInterestRatio': {
      const { shares_shorted, public_float, short_interest_ratio_pct, exceeds_float, squeeze_risk } = result;
      const squeezeExplain = squeeze_risk === 'HIGH'
        ? 'This is in squeeze territory. A sharp upward move in the stock could force a cascade of short sellers scrambling to buy at the same time, driving the price even higher and making it harder for remaining shorts to exit.'
        : squeeze_risk === 'ELEVATED'
        ? 'Elevated short interest means the stock has significant bearish positioning. Any positive news could trigger rapid covering.'
        : 'Normal short interest level. Standard market conditions with no particular squeeze pressure.';
      return [
        {
          label: 'How crowded the short side is',
          tone: short_interest_ratio_pct > 20 ? 'critical' : short_interest_ratio_pct > 10 ? 'warn' : 'neutral',
          text: `${fmtPct(short_interest_ratio_pct, 1)} of the public float has been sold short. ${exceeds_float ? `It exceeds 100% of available shares, which is possible because borrowed shares can be re-lent and shorted again, creating chains of short positions on the same underlying stock.` : ''} Squeeze risk is ${squeeze_risk}. ${squeezeExplain}`,
        },
        {
          label: 'The GameStop lesson in one paragraph',
          tone: 'info',
          text: `In January 2021, GameStop's short interest exceeded 140% of its float. When the stock started rising, short sellers rushed to cover, buying pushed the price higher, which forced more short sellers to cover, which pushed the price higher still. The stock went from $17 to $347 in a month. Melvin Capital, one of the largest short sellers, lost 53% of its investments on that single position. High short interest is a flashing warning sign for anyone holding a short position.`,
        },
      ];
    }

    default:
      return [];
  }
}

// ─── Calculator definitions ─────────────────────────────────────────────────

const FREQ_OPTIONS = [
  { value: 1, label: 'Annually' }, { value: 2, label: 'Semi-annually' },
  { value: 4, label: 'Quarterly' }, { value: 12, label: 'Monthly' },
  { value: 52, label: 'Weekly' }, { value: 365, label: 'Daily' },
];

const CALCULATORS = [
  {
    id: 'simpleInterest', label: 'Simple Interest', group: 'Growth', code: 'SI',
    description: 'Interest calculated only on the original principal. Every year earns the same fixed amount, with no snowballing effect.',
    fields: [
      { key: 'principal', label: 'Starting Amount', type: 'currency', default: 10000 },
      { key: 'rate', label: 'Annual Rate', type: 'pct', default: 6 },
      { key: 'years', label: 'Duration (Years)', type: 'years', default: 5 },
    ],
    calc: 'simpleInterest',
    outputs: [
      { key: 'future_value', label: 'Future Value', format: 'currency', primary: true },
      { key: 'interest', label: 'Interest Earned', format: 'currency' },
    ],
    chart: true,
  },
  {
    id: 'compoundInterest', label: 'Compound Interest', group: 'Growth', code: 'CI',
    description: 'Interest earned on interest already earned. Creates an exponential curve that rewards patience over time.',
    fields: [
      { key: 'principal', label: 'Starting Amount', type: 'currency', default: 10000 },
      { key: 'rate', label: 'Annual Rate', type: 'pct', default: 8 },
      { key: 'years', label: 'Duration (Years)', type: 'years', default: 20 },
    ],
    calc: 'compoundInterest',
    outputs: [
      { key: 'future_value', label: 'Future Value', format: 'currency', primary: true },
      { key: 'interest', label: 'Total Growth', format: 'currency' },
    ],
    chart: true,
  },
  {
    id: 'futureValue', label: 'Future Value', group: 'Time Value', code: 'FV',
    description: 'What a lump sum grows into at a given rate over time.',
    fields: [
      { key: 'present_value', label: 'Amount Today', type: 'currency', default: 5000 },
      { key: 'rate', label: 'Expected Return', type: 'pct', default: 7 },
      { key: 'years', label: 'Time Horizon (Yrs)', type: 'years', default: 10 },
    ],
    calc: 'futureValue',
    outputs: [{ key: 'future_value', label: 'Future Value', format: 'currency', primary: true }],
  },
  {
    id: 'presentValue', label: 'Present Value', group: 'Time Value', code: 'PV',
    description: 'The equivalent worth today of a future cash flow, discounted back at a given rate.',
    fields: [
      { key: 'future_value', label: 'Future Amount', type: 'currency', default: 20000 },
      { key: 'rate', label: 'Discount Rate', type: 'pct', default: 6 },
      { key: 'years', label: 'Years Away', type: 'years', default: 8 },
    ],
    calc: 'presentValue',
    outputs: [{ key: 'present_value', label: 'Present Value', format: 'currency', primary: true }],
  },
  {
    id: 'impliedRate', label: 'Implied Rate', group: 'Time Value', code: 'IR',
    description: 'Reverse-engineer the annual return embedded in any investment given entry and exit values.',
    fields: [
      { key: 'present_value', label: 'Amount Paid', type: 'currency', default: 8000 },
      { key: 'future_value', label: 'Amount Received', type: 'currency', default: 15000 },
      { key: 'years', label: 'Holding Period (Yrs)', type: 'years', default: 7 },
    ],
    calc: 'impliedRate',
    outputs: [{ key: 'implied_rate_pct', label: 'Annual Return', format: 'pct', primary: true }],
  },
  {
    id: 'continuousCompounding', label: 'Continuous Compounding', group: 'Advanced', code: 'CC',
    description: 'The theoretical upper bound of compounding — infinitely frequent. Uses Euler\'s number. Used in options pricing.',
    fields: [
      { key: 'principal', label: 'Starting Amount', type: 'currency', default: 10000 },
      { key: 'rate', label: 'Annual Rate', type: 'pct', default: 8 },
      { key: 'years', label: 'Duration (Years)', type: 'years', default: 10 },
    ],
    calc: 'continuousCompounding',
    outputs: [
      { key: 'future_value', label: 'Final Value (Continuous)', format: 'currency', primary: true },
      { key: 'annualFV', label: 'Annual Compounding (Comparison)', format: 'currency' },
    ],
    chart: true,
  },
  {
    id: 'timeToDouble', label: 'Time to Double', group: 'Advanced', code: 'TTD',
    description: 'How many years to double your money at a given rate. Includes the Rule of 72 estimate.',
    fields: [{ key: 'rate', label: 'Annual Rate', type: 'pct', default: 7 }],
    calc: 'timeToDouble',
    outputs: [
      { key: 'years_to_double', label: 'Years to Double (Exact)', format: 'number', decimals: 2, primary: true },
      { key: 'years_rule72', label: 'Rule of 72 Estimate', format: 'number', decimals: 1 },
    ],
  },
  {
    id: 'compoundingConversion', label: 'Compounding Frequency', group: 'Advanced', code: 'CF',
    description: 'Convert between compounding frequencies and reveal the true Effective Annual Rate.',
    fields: [
      { key: 'rate', label: 'Nominal Rate', type: 'pct', default: 6 },
      { key: 'freq_from', label: 'Current Frequency', type: 'freq', default: 12 },
      { key: 'freq_to', label: 'Target Frequency', type: 'freq', default: 1 },
    ],
    calc: 'compoundingConversion',
    outputs: [
      { key: 'nominal_rate_converted_pct', label: 'Equivalent Nominal Rate', format: 'pct', primary: true },
      { key: 'effective_annual_rate_pct', label: 'Effective Annual Rate', format: 'pct' },
    ],
  },
  {
    id: 'forwardRate', label: 'Forward Rate', group: 'Rates', code: 'FR',
    description: 'The arbitrage-free interest rate for a future period, derived from two spot rates today.',
    fields: [
      { key: 'spot_rate_s', label: 'Short-Term Spot Rate', type: 'pct', default: 4 },
      { key: 'maturity_s', label: 'Short Maturity (Yrs)', type: 'years', default: 2 },
      { key: 'spot_rate_t', label: 'Long-Term Spot Rate', type: 'pct', default: 5.5 },
      { key: 'maturity_t', label: 'Long Maturity (Yrs)', type: 'years', default: 5 },
    ],
    calc: 'forwardRate',
    outputs: [
      { key: 'forward_rate_pct', label: 'Implied Forward Rate', format: 'pct', primary: true },
      { key: 'forward_tenor', label: 'Forward Period', format: 'years' },
    ],
  },
  {
    id: 'fisherEquation', label: 'Fisher Equation', group: 'Rates', code: 'FE',
    description: 'Strip inflation out of any interest rate to find the real purchasing-power return.',
    fields: [
      { key: 'nominal_rate', label: 'Nominal Interest Rate', type: 'pct', default: 7 },
      { key: 'inflation_rate', label: 'Expected Inflation', type: 'pct', default: 3.5 },
    ],
    calc: 'fisherEquation',
    outputs: [
      { key: 'real_rate_exact_pct', label: 'Real Return (Exact)', format: 'pct', primary: true },
      { key: 'real_rate_approx_pct', label: 'Real Return (Approx.)', format: 'pct' },
    ],
  },
  {
    id: 'retirement', label: 'Retirement Savings', group: 'Planning', code: 'RS',
    description: 'Work backwards from a retirement target to the exact savings needed, adjusted for inflation and returns.',
    fields: [
      { key: 'target_amount', label: "Target Nest Egg (Today's $)", type: 'currency', default: 1000000 },
      { key: 'discount_rate', label: 'Inflation Assumption', type: 'pct', default: 3 },
      { key: 'investment_return', label: 'Investment Return', type: 'pct', default: 8 },
      { key: 'years', label: 'Years Until Retirement', type: 'years', default: 30 },
    ],
    calc: 'retirement',
    outputs: [
      { key: 'annual_contribution', label: 'Annual Contribution', format: 'currency', primary: true },
      { key: 'monthly_contribution', label: 'Monthly Contribution', format: 'currency' },
      { key: 'future_value_needed', label: 'Inflation-Adjusted Target', format: 'currency' },
      { key: 'total_contributions', label: "Total You'll Contribute", format: 'currency' },
      { key: 'growth_from_returns', label: 'Growth From Returns', format: 'currency' },
    ],
  },
  // ── Lesson 3 ────────────────────────────────────────────────────────────
  {
    id: 'bondPriceAnnual', label: 'Bond Pricing', group: 'Bonds', code: 'BP',
    description: 'Price a bond by discounting all future coupon payments and the face value repayment to today\'s money.',
    fields: [
      { key: 'face_value', label: 'Face Value (Par)', type: 'currency', default: 1000000 },
      { key: 'coupon_rate', label: 'Coupon Rate', type: 'pct', default: 4.5 },
      { key: 'years', label: 'Years to Maturity', type: 'years', default: 5 },
      { key: 'discount_rate', label: 'Market Rate (Discount)', type: 'pct', default: 5 },
    ],
    calc: 'bondPriceAnnual',
    outputs: [
      { key: 'bond_price', label: 'Bond Price', format: 'currency', primary: true },
      { key: 'annual_coupon', label: 'Annual Coupon Payment', format: 'currency' },
      { key: 'par_diff', label: 'Premium / (Discount) vs Par', format: 'currency' },
    ],
    chart: true,
  },
  {
    id: 'yieldToMaturity', label: 'Yield to Maturity', group: 'Bonds', code: 'YTM',
    description: 'Find the true annual return on a bond given its current market price, holding to maturity.',
    fields: [
      { key: 'market_price', label: 'Current Market Price', type: 'currency', default: 950 },
      { key: 'face_value', label: 'Face Value (Par)', type: 'currency', default: 1000 },
      { key: 'coupon_rate', label: 'Coupon Rate', type: 'pct', default: 4 },
      { key: 'years', label: 'Years to Maturity', type: 'years', default: 4 },
      { key: 'frequency', label: 'Coupon Frequency', type: 'freq', default: 1 },
    ],
    calc: 'yieldToMaturity',
    outputs: [
      { key: 'ytm_pct', label: 'Yield to Maturity', format: 'pct', primary: true },
      { key: 'price_vs_par', label: 'Price vs Par', format: 'currency' },
    ],
  },
  {
    id: 'zeroCouponYield', label: 'Zero-Coupon Bond Yield', group: 'Bonds', code: 'ZCY',
    description: 'Compute the implied yield and spot rate from a zero-coupon bond trading at a discount.',
    fields: [
      { key: 'face_value', label: 'Face Value', type: 'currency', default: 1000 },
      { key: 'market_price', label: 'Current Price', type: 'currency', default: 630 },
      { key: 'years', label: 'Years to Maturity', type: 'years', default: 10 },
    ],
    calc: 'zeroCouponYield',
    outputs: [
      { key: 'zero_coupon_yield_pct', label: 'Implied Yield / Spot Rate', format: 'pct', primary: true },
      { key: 'discount_amount', label: 'Discount from Face Value', format: 'currency' },
    ],
  },
  {
    id: 'creditSpread', label: 'Credit Spread', group: 'Bonds', code: 'CS',
    description: 'The extra yield a risky bond pays over a risk-free government bond of the same maturity.',
    fields: [
      { key: 'risky_yield', label: 'Corporate Bond Yield', type: 'pct', default: 4 },
      { key: 'risk_free_yield', label: 'Government Bond Yield', type: 'pct', default: 3 },
    ],
    calc: 'creditSpread',
    outputs: [
      { key: 'credit_spread_pct', label: 'Credit Spread (%)', format: 'pct', primary: true },
      { key: 'credit_spread_bps', label: 'Credit Spread (bps)', format: 'number', decimals: 0 },
    ],
  },
  {
    id: 'bidAskSpread', label: 'Bid-Ask Spread', group: 'Bonds', code: 'BAS',
    description: 'The difference between what a dealer will pay and what they will sell for. The profit margin of market makers.',
    fields: [
      { key: 'ask_price', label: 'Ask Price (Dealer Sells At)', type: 'currency', default: 101 },
      { key: 'bid_price', label: 'Bid Price (Dealer Buys At)', type: 'currency', default: 100.5 },
    ],
    calc: 'bidAskSpread',
    outputs: [
      { key: 'spread', label: 'Bid-Ask Spread', format: 'currency', primary: true },
      { key: 'spread_pct', label: 'Spread (% of Mid)', format: 'pct' },
      { key: 'mid_price', label: 'Mid Price', format: 'currency' },
    ],
  },
  {
    id: 'shortSalePnL', label: 'Short Sale P&L', group: 'Short Selling', code: 'SSP',
    description: 'Calculate the net profit from a short sale after financing costs. Borrow a security, sell it, buy it back cheaper.',
    fields: [
      { key: 'shares', label: 'Shares Shorted', type: 'number', default: 500000 },
      { key: 'borrow_price', label: 'Borrow Price (per share)', type: 'currency', default: 80 },
      { key: 'short_price', label: 'Short Sale Price (per share)', type: 'currency', default: 79.20 },
      { key: 'cover_price', label: 'Cover Price (per share)', type: 'currency', default: 72.33 },
      { key: 'borrow_rate', label: 'Annual Borrow Rate', type: 'pct', default: 5 },
      { key: 'holding_years', label: 'Holding Period (Years)', type: 'years', default: 0.5 },
    ],
    calc: 'shortSalePnL',
    outputs: [
      { key: 'net_pnl', label: 'Net Profit / Loss', format: 'currency', primary: true },
      { key: 'gross_pnl', label: 'Gross P&L (Before Financing)', format: 'currency' },
      { key: 'financing_cost', label: 'Financing Cost', format: 'currency' },
      { key: 'return_on_borrowed', label: 'Return on Borrowed Value', format: 'pct' },
    ],
  },
  {
    id: 'shortInterestRatio', label: 'Short Interest Ratio', group: 'Short Selling', code: 'SIR',
    description: 'How much of a stock\'s public float is currently sold short. A key indicator of short-squeeze risk.',
    fields: [
      { key: 'shares_shorted', label: 'Shares Currently Shorted', type: 'number', default: 150 },
      { key: 'public_float', label: 'Total Public Float (Shares)', type: 'number', default: 100 },
    ],
    calc: 'shortInterestRatio',
    outputs: [
      { key: 'short_interest_ratio_pct', label: 'Short Interest Ratio', format: 'pct', primary: true },
      { key: 'squeeze_risk', label: 'Squeeze Risk Level', format: 'text' },
    ],
  },
];

const GROUPS = ['Growth', 'Time Value', 'Advanced', 'Rates', 'Planning', 'Bonds', 'Short Selling'];
const GROUP_META = {
  Growth:          { abbr: 'GRW', description: 'Basic interest and balance growth projections' },
  'Time Value':    { abbr: 'TVM', description: 'Discounting and present/future value conversions' },
  Advanced:        { abbr: 'ADV', description: 'Compounding mechanics and theoretical limits' },
  Rates:           { abbr: 'RTS', description: 'Rate analysis, forward pricing, and inflation adjustment' },
  Planning:        { abbr: 'PLN', description: 'Long-term savings and retirement planning tools' },
  Bonds:           { abbr: 'BND', description: 'Bond pricing, yield to maturity, credit risk, and spreads' },
  'Short Selling': { abbr: 'SHT', description: 'Short sale mechanics, financing costs, and squeeze risk' },
};

// ─── Inline styles (no CSS module dependency) ────────────────────────────────

const S = {
  page: {
    minHeight: '100vh',
    display: 'flex',
    flexDirection: 'column',
    background: '#f7f6f3',
    fontFamily: "'DM Sans', system-ui, sans-serif",
    color: '#1a1a18',
  },

  footer: {
    flexShrink: 0,
    marginTop: 'auto',
    background: '#fff',
    borderTop: '1px solid #e0ddd6',
    padding: '14px 32px',
    textAlign: 'center',
    fontSize: 11,
    color: '#a09887',
    fontFamily: "'DM Sans', system-ui, sans-serif",
  },
  page: { minHeight: '100vh', background: '#f7f6f3', fontFamily: "'Georgia', 'Times New Roman', serif", color: '#1a1a18' },
  banner: { background: '#1a3a6b', color: '#c8d8f0', fontSize: 11, letterSpacing: '0.05em', padding: '7px 24px', textAlign: 'center' },
  header: { background: '#fff', borderBottom: '1px solid #e0ddd6', padding: '28px 32px 20px' },
  headerInner: { maxWidth: 960, margin: '0 auto', display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', gap: 16, flexWrap: 'wrap' },
  breadcrumb: { fontSize: 11, color: '#8a8678', letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 8 },
  sep: { margin: '0 6px', opacity: 0.4 },
  pageTitle: { fontSize: 26, fontWeight: 700, letterSpacing: '-0.02em', margin: '0 0 4px', color: '#0f1f3d' },
  pageSubtitle: { fontSize: 13, color: '#6b6459', margin: 0, fontFamily: "'Georgia', serif", fontStyle: 'italic' },
  metaBlock: { display: 'flex', gap: 20, alignItems: 'center' },
  metaStat: { textAlign: 'center' },
  metaNum: { display: 'block', fontSize: 22, fontWeight: 700, color: '#1a3a6b', lineHeight: 1 },
  metaLabel: { fontSize: 10, color: '#8a8678', letterSpacing: '0.1em', textTransform: 'uppercase' },
  metaDivider: { width: 1, height: 32, background: '#e0ddd6' },
  toolbar: { background: '#fff', borderBottom: '1px solid #e0ddd6', position: 'sticky', top: 0, zIndex: 10 },
  toolbarInner: { maxWidth: 960, margin: '0 auto', padding: '0 32px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap', minHeight: 48 },
  filterTabs: { display: 'flex', gap: 0, flexWrap: 'wrap' },
  filterTab: { padding: '13px 14px', fontSize: 12, fontWeight: 500, background: 'none', border: 'none', cursor: 'pointer', color: '#6b6459', borderBottom: '2px solid transparent', transition: 'all 0.15s', letterSpacing: '0.02em', fontFamily: "'Georgia', serif" },
  filterTabActive: { color: '#1a3a6b', borderBottom: '2px solid #1a3a6b', fontWeight: 700 },
  searchWrap: { display: 'flex', alignItems: 'center', gap: 8, background: '#f7f6f3', border: '1px solid #e0ddd6', borderRadius: 4, padding: '5px 10px', minWidth: 180 },
  searchInput: { border: 'none', background: 'none', outline: 'none', fontSize: 12, color: '#1a1a18', width: 140, fontFamily: 'inherit' },
  main: { maxWidth: 960, margin: '0 auto', padding: '28px 32px 60px' },

  group: { marginBottom: 32 },
  groupHeader: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 },
  groupLeft: { display: 'flex', alignItems: 'center', gap: 12 },
  groupAbbr: { background: '#1a3a6b', color: '#fff', fontSize: 10, fontWeight: 700, letterSpacing: '0.12em', padding: '3px 7px', borderRadius: 3, fontFamily: 'monospace' },
  groupTitle: { fontSize: 15, fontWeight: 700, margin: '0 0 2px', color: '#0f1f3d', letterSpacing: '-0.01em' },
  groupDesc: { fontSize: 11, color: '#8a8678', margin: 0 },
  groupCount: { fontSize: 11, color: '#a09887', letterSpacing: '0.06em' },

  panel: { background: '#fff', border: '1px solid #e5e2da', borderRadius: 6, marginBottom: 6, overflow: 'hidden', transition: 'box-shadow 0.2s' },
  panelOpen: { boxShadow: '0 2px 12px rgba(26,58,107,0.08)', borderColor: '#c8d0e0' },
  panelHeader: { width: '100%', display: 'flex', alignItems: 'center', gap: 10, padding: '13px 16px', background: 'none', border: 'none', cursor: 'pointer', textAlign: 'left', transition: 'background 0.15s' },
  panelCode: { fontSize: 9, fontWeight: 700, letterSpacing: '0.12em', color: '#8a8678', background: '#f0ede8', padding: '2px 5px', borderRadius: 2, fontFamily: 'monospace', minWidth: 28, textAlign: 'center' },
  panelTitle: { fontSize: 13, fontWeight: 600, color: '#1a1a18', flex: 1 },
  panelResult: { fontSize: 13, fontWeight: 700, color: '#1a3a6b', marginRight: 4 },
  panelChevron: { fontSize: 9, color: '#b0a898' },

  panelBody: { padding: '0 16px 20px', borderTop: '1px solid #f0ede8' },
  panelDesc: { fontSize: 12, color: '#6b6459', margin: '12px 0 16px', lineHeight: 1.65, fontStyle: 'italic' },
  layout: { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20 },
  layoutFull: { display: 'grid', gridTemplateColumns: '1fr', gap: 20 },

  sectionLabel: { fontSize: 9, fontWeight: 700, letterSpacing: '0.12em', textTransform: 'uppercase', color: '#a09887', marginBottom: 10, display: 'block' },

  field: { marginBottom: 14 },
  fieldLabel: { display: 'block', fontSize: 11, fontWeight: 600, color: '#4a4640', marginBottom: 4, letterSpacing: '0.02em' },
  inputRow: { display: 'flex', alignItems: 'center', border: '1px solid #ddd9d1', borderRadius: 4, overflow: 'hidden', background: '#fff' },
  adornment: { padding: '0 8px', fontSize: 12, color: '#8a8678', background: '#f7f6f3', borderRight: '1px solid #ddd9d1', height: 32, display: 'flex', alignItems: 'center' },
  adornmentRight: { borderRight: 'none', borderLeft: '1px solid #ddd9d1' },
  input: { flex: 1, border: 'none', outline: 'none', padding: '0 8px', height: 32, fontSize: 13, color: '#1a1a18', background: 'transparent', fontFamily: 'monospace' },
  select: { width: '100%', border: '1px solid #ddd9d1', borderRadius: 4, padding: '0 8px', height: 32, fontSize: 12, color: '#1a1a18', background: '#fff', outline: 'none', fontFamily: 'inherit' },
  range: { width: '100%', marginTop: 5, accentColor: '#1a3a6b', height: 3 },

  actions: { display: 'flex', gap: 8, marginTop: 4 },
  btnPrimary: { background: '#1a3a6b', color: '#fff', border: 'none', borderRadius: 4, padding: '7px 16px', fontSize: 12, fontWeight: 600, cursor: 'pointer', letterSpacing: '0.03em', fontFamily: 'inherit' },
  btnGhost: { background: 'none', color: '#6b6459', border: '1px solid #ddd9d1', borderRadius: 4, padding: '7px 12px', fontSize: 12, cursor: 'pointer', fontFamily: 'inherit' },

  placeholder: { display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 6, minHeight: 120, color: '#b0a898', fontSize: 12 },
  placeholderIcon: { fontSize: 24, opacity: 0.3 },

  outputTable: { display: 'flex', flexDirection: 'column', gap: 2 },
  outputRow: { display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', padding: '7px 10px', borderRadius: 4, background: '#f7f6f3' },
  outputRowPrimary: { background: '#eef2f9', borderLeft: '3px solid #1a3a6b' },
  outputLabel: { fontSize: 11, color: '#6b6459' },
  outputValue: { fontSize: 13, fontWeight: 700, color: '#1a1a18', fontFamily: 'monospace' },

  chartBox: { marginTop: 14 },
  chartLabel: { fontSize: 10, color: '#a09887', letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 4 },
  chartAxis: { display: 'flex', justifyContent: 'space-between', fontSize: 10, color: '#b0a898', marginTop: 3 },

  statusBadge: { fontSize: 9, background: '#e8f0e8', color: '#2e7d32', padding: '2px 6px', borderRadius: 10, fontWeight: 700, letterSpacing: '0.08em' },

  retireBar: { display: 'flex', height: 8, borderRadius: 4, overflow: 'hidden', background: '#f0ede8', margin: '8px 0 4px' },
  retireFill: { height: '100%', transition: 'width 0.4s' },
  retireLegend: { display: 'flex', gap: 16, fontSize: 10, color: '#6b6459' },
  dot: { display: 'inline-block', width: 8, height: 8, borderRadius: '50%', marginRight: 4 },

  insightsWrap: { marginTop: 16, borderTop: '1px solid #f0ede8', paddingTop: 14 },
  insightsGrid: { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 },
  insight: { padding: '12px 14px', borderRadius: 5, borderLeft: '3px solid' },
  insightTitle: { fontSize: 10, fontWeight: 700, letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 6 },
  insightText: { fontSize: 12, lineHeight: 1.72, margin: 0, color: '#2a2a28' },

  toneColors: {
    neutral:   { bg: '#f7f6f3', border: '#c8c4bc', title: '#6b6459' },
    positive:  { bg: '#f0f7f0', border: '#4caf50', title: '#2e7d32' },
    warn:      { bg: '#fdf8f0', border: '#f0a030', title: '#a06010' },
    critical:  { bg: '#fdf0f0', border: '#e53935', title: '#c62828' },
    info:      { bg: '#f0f4fc', border: '#5c85c8', title: '#1a3a6b' },
    highlight: { bg: '#fdf6e8', border: '#d4a017', title: '#8b6914' },
  },

  footer: { background: '#fff', borderTop: '1px solid #e0ddd6', padding: '14px 32px', textAlign: 'center', fontSize: 11, color: '#a09887' },
  empty: { textAlign: 'center', padding: '60px 0', color: '#8a8678' },
};

// ─── Chart ───────────────────────────────────────────────────────────────────

function ScheduleChart({ data }) {
  if (!data || data.length < 2) return null;
  const vals = data.map(d => d.value);
  const min = Math.min(...vals), max = Math.max(...vals);
  const range = max - min || 1;
  const W = 400, H = 80, pad = { l: 0, r: 0, t: 6, b: 0 };
  const pts = data.map((d, i) => [
    pad.l + (i / (data.length - 1)) * (W - pad.l - pad.r),
    pad.t + (H - pad.t - pad.b) - ((d.value - min) / range) * (H - pad.t - pad.b),
  ]);
  const path = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0]},${p[1]}`).join(' ');
  const area = `${path} L${pts[pts.length - 1][0]},${H} L${pts[0][0]},${H} Z`;
  return (
    <div style={S.chartBox}>
      <div style={S.chartLabel}>Balance Over Time</div>
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" style={{ display: 'block' }}>
        <defs>
          <linearGradient id="cg" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#1a3a6b" stopOpacity="0.12" />
            <stop offset="100%" stopColor="#1a3a6b" stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={area} fill="url(#cg)" />
        <path d={path} fill="none" stroke="#1a3a6b" strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" />
        <circle cx={pts[pts.length - 1][0]} cy={pts[pts.length - 1][1]} r="3.5" fill="#1a3a6b" />
      </svg>
      <div style={S.chartAxis}>
        <span>Year 0</span><span>Year {data[data.length - 1].year}</span>
      </div>
    </div>
  );
}

// ─── Field Input ─────────────────────────────────────────────────────────────

function FieldInput({ field, value, onChange }) {
  if (field.type === 'freq') {
    return (
      <div style={S.field}>
        <label style={S.fieldLabel}>{field.label}</label>
        <select style={S.select} value={value} onChange={e => onChange(field.key, Number(e.target.value))}>
          {FREQ_OPTIONS.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
        </select>
      </div>
    );
  }
  const prefix = field.type === 'currency' ? '$' : '';
  const suffix = field.type === 'pct' ? '%' : (field.type === 'years' ? 'yrs' : '');
  const showRange = ['pct', 'years', 'currency'].includes(field.type);
  return (
    <div style={S.field}>
      <label style={S.fieldLabel}>{field.label}</label>
      <div style={S.inputRow}>
        {prefix && <span style={S.adornment}>{prefix}</span>}
        <input
          type="number" style={S.input} value={value} min={0}
          step={field.type === 'pct' ? 0.1 : field.type === 'years' ? 0.5 : 1}
          onChange={e => onChange(field.key, parseFloat(e.target.value) || 0)}
        />
        {suffix && <span style={{ ...S.adornment, ...S.adornmentRight }}>{suffix}</span>}
      </div>
      {showRange && (
        <input type="range" style={S.range} value={value}
          min={field.type === 'pct' ? 0.1 : field.type === 'years' ? 0.5 : 100}
          max={field.type === 'pct' ? 30 : field.type === 'years' ? 50 : (field.key === 'target_amount' ? 5000000 : 5000000)}
          step={field.type === 'pct' ? 0.1 : 1}
          onChange={e => onChange(field.key, parseFloat(e.target.value))}
        />
      )}
    </div>
  );
}

// ─── Calculator Panel ─────────────────────────────────────────────────────────

function CalculatorPanel({ config, isOpen, onToggle }) {
  const [inputs, setInputs] = useState(() =>
    Object.fromEntries(config.fields.map(f => [f.key, f.default]))
  );
  const [result, setResult] = useState(null);
  const [ran, setRan] = useState(false);

  const handleChange = useCallback((key, val) => setInputs(p => ({ ...p, [key]: val })), []);

  useEffect(() => {
    if (!ran || !isOpen) return;
    try { setResult(calcEngine[config.calc](inputs)); } catch {}
  }, [inputs, ran, isOpen, config.calc]);

  const handleRun = () => {
    try { setResult(calcEngine[config.calc](inputs)); setRan(true); } catch (e) { console.error(e); }
  };
  const handleReset = () => {
    setInputs(Object.fromEntries(config.fields.map(f => [f.key, f.default])));
    setResult(null); setRan(false);
  };

  const primary = config.outputs.find(o => o.primary);
  const primaryRaw = result?.[primary?.key];
  const formatVal = (raw, o) => {
    if (raw == null || raw === '' || (typeof raw === 'number' && isNaN(raw))) return '--';
    if (o.format === 'currency') return fmtCurrency(raw);
    if (o.format === 'pct') return fmtPct(raw, o.decimals ?? 2);
    if (o.format === 'years') return `${fmt(raw, 1)} yrs`;
    if (o.format === 'text') return String(raw);
    return fmt(raw, o.decimals ?? 2);
  };
  const displayPrimary = primaryRaw != null && !isNaN(primaryRaw) ? formatVal(primaryRaw, primary) : null;
  const insights = buildInsights(config.id, inputs, result);

  // narrow layout for short-field calculators
  const manyFields = config.fields.length >= 4;

  return (
    <div style={{ ...S.panel, ...(isOpen ? S.panelOpen : {}) }}>
      <button style={S.panelHeader} onClick={onToggle}
        onMouseEnter={e => e.currentTarget.style.background = '#fafaf8'}
        onMouseLeave={e => e.currentTarget.style.background = ''}
      >
        <span style={S.panelCode}>{config.code}</span>
        <span style={S.panelTitle}>{config.label}</span>
        {displayPrimary && !isOpen && <span style={S.panelResult}>{displayPrimary}</span>}
        <span style={S.panelChevron}>{isOpen ? '▲' : '▼'}</span>
      </button>

      {isOpen && (
        <div style={S.panelBody}>
          <p style={S.panelDesc}>{config.description}</p>

          <div style={manyFields ? S.layout : S.layoutFull}>
            {/* Inputs */}
            <div>
              <span style={S.sectionLabel}>Parameters</span>
              {config.fields.map(f => (
                <FieldInput key={f.key} field={f} value={inputs[f.key]} onChange={handleChange} />
              ))}
              <div style={S.actions}>
                <button style={S.btnPrimary} onClick={handleRun}>Calculate</button>
                <button style={S.btnGhost} onClick={handleReset}>Reset</button>
              </div>
            </div>

            {/* Results */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                <span style={S.sectionLabel}>Results</span>
                {ran && result && <span style={S.statusBadge}>Computed</span>}
              </div>

              {!result ? (
                <div style={S.placeholder}>
                  <span style={S.placeholderIcon}>—</span>
                  <span>Enter parameters and click Calculate</span>
                </div>
              ) : (
                <>
                  <div style={S.outputTable}>
                    {config.outputs.map(o => (
                      <div key={o.key} style={{ ...S.outputRow, ...(o.primary ? S.outputRowPrimary : {}) }}>
                        <span style={S.outputLabel}>{o.label}</span>
                        <span style={{ ...S.outputValue, ...(o.primary ? { color: '#1a3a6b', fontSize: 15 } : {}) }}>
                          {formatVal(result?.[o.key], o)}
                        </span>
                      </div>
                    ))}
                  </div>

                  {config.chart && result.schedule && <ScheduleChart data={result.schedule} />}

                  {config.id === 'retirement' && result && (
                    <div style={{ marginTop: 14 }}>
                      <div style={{ fontSize: 10, color: '#a09887', letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 6 }}>Balance Composition</div>
                      <div style={S.retireBar}>
                        <div style={{ ...S.retireFill, width: `${(result.total_contributions / result.future_value_needed) * 100}%`, background: '#1a3a6b' }} />
                        <div style={{ ...S.retireFill, width: `${(result.growth_from_returns / result.future_value_needed) * 100}%`, background: '#3d8b40' }} />
                      </div>
                      <div style={S.retireLegend}>
                        <span><span style={{ ...S.dot, background: '#1a3a6b' }} />Your Contributions</span>
                        <span><span style={{ ...S.dot, background: '#3d8b40' }} />Investment Returns</span>
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>

          {/* Insights */}
          {result && insights.length > 0 && (
            <div style={S.insightsWrap}>
              <span style={{ ...S.sectionLabel, marginBottom: 10 }}>Analysis</span>
              <div style={S.insightsGrid}>
                {insights.map((ins, i) => {
                  const tc = S.toneColors[ins.tone] || S.toneColors.neutral;
                  return (
                    <div key={i} style={{ ...S.insight, background: tc.bg, borderLeftColor: tc.border }}>
                      <div style={{ ...S.insightTitle, color: tc.title }}>{ins.label}</div>
                      <p style={S.insightText}>{ins.text}</p>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ─── Group Section ────────────────────────────────────────────────────────────

function GroupSection({ group, calculators }) {
  const [openId, setOpenId] = useState(null);
  const meta = GROUP_META[group];
  return (
    <section style={S.group}>
      <div style={S.groupHeader}>
        <div style={S.groupLeft}>
          <span style={S.groupAbbr}>{meta.abbr}</span>
          <div>
            <h2 style={S.groupTitle}>{group}</h2>
            <p style={S.groupDesc}>{meta.description}</p>
          </div>
        </div>
        <span style={S.groupCount}>{calculators.length} {calculators.length === 1 ? 'tool' : 'tools'}</span>
      </div>
      <div>
        {calculators.map(calc => (
          <CalculatorPanel
            key={calc.id} config={calc}
            isOpen={openId === calc.id}
            onToggle={() => setOpenId(p => p === calc.id ? null : calc.id)}
          />
        ))}
      </div>
    </section>
  );
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function TimeValuePage() {
  const [searchQuery, setSearchQuery] = useState('');
  const [activeGroup, setActiveGroup] = useState(null);

  const filtered = CALCULATORS.filter(c => {
    const gm = activeGroup ? c.group === activeGroup : true;
    if (!searchQuery) return gm;
    const q = searchQuery.toLowerCase();
    return gm && (c.label.toLowerCase().includes(q) || c.group.toLowerCase().includes(q) || c.description.toLowerCase().includes(q));
  });

  const groupedFiltered = GROUPS.map(g => ({ group: g, calcs: filtered.filter(c => c.group === g) })).filter(g => g.calcs.length > 0);

  return (
    <div style={S.page}>
      <div style={S.banner}>
        All outputs are dynamically generated based on your inputs to support exploration and understanding.
      </div>

      <header style={S.header}>
        <div style={S.headerInner}>
          <div>
            <div style={S.breadcrumb}><span>Scenarios</span><span style={S.sep}>/</span><span>Horizon</span></div>
            <h1 style={S.pageTitle}>Time Value of Money</h1>
            <p style={S.pageSubtitle}>Compounding, discounting, rate analysis, bonds, and short selling calculators</p>
          </div>
          <div style={S.metaBlock}>
            <div style={S.metaStat}><span style={S.metaNum}>{CALCULATORS.length}</span><span style={S.metaLabel}>Tools</span></div>
            <div style={S.metaDivider} />
            <div style={S.metaStat}><span style={S.metaNum}>{GROUPS.length}</span><span style={S.metaLabel}>Categories</span></div>
          </div>
        </div>
      </header>

      <div style={S.toolbar}>
        <div style={S.toolbarInner}>
          <div style={S.filterTabs}>
            {['All', ...GROUPS].map(g => (
              <button key={g} style={{
                ...S.filterTab,
                ...((!activeGroup && g === 'All') || activeGroup === g ? S.filterTabActive : {}),
              }} onClick={() => setActiveGroup(g === 'All' ? null : (g === activeGroup ? null : g))}>
                {g}
              </button>
            ))}
          </div>
          <div style={S.searchWrap}>
            <svg width="12" height="12" viewBox="0 0 16 16" fill="none">
              <circle cx="7" cy="7" r="5" stroke="#a09887" strokeWidth="1.5" />
              <path d="M11 11l3 3" stroke="#a09887" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
            <input style={S.searchInput} placeholder="Search tools..." value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)} />
            {searchQuery && <button style={{ border: 'none', background: 'none', cursor: 'pointer', color: '#a09887', fontSize: 14, padding: 0 }} onClick={() => setSearchQuery('')}>×</button>}
          </div>
        </div>
      </div>

      <main style={S.main}>
        {groupedFiltered.length === 0 ? (
          <div style={S.empty}>
            <p style={{ fontSize: 15, fontWeight: 600, marginBottom: 6 }}>No tools found</p>
            <p style={{ fontSize: 12, marginBottom: 16 }}>Adjust your search or filter.</p>
            <button style={S.btnGhost} onClick={() => { setSearchQuery(''); setActiveGroup(null); }}>Clear Filters</button>
          </div>
        ) : (
          groupedFiltered.map(({ group, calcs }) => <GroupSection key={group} group={group} calculators={calcs} />)
        )}
      </main>

      <footer style={S.footer}>
        Horizon — Time Value Calculator Suite &nbsp;|&nbsp; Results are for educational purposes only and do not constitute financial advice.
      </footer>
    </div>
  );
}