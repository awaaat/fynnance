"""
leverage_calcs.py  -  Leverage & Non-linearity Formula Engine
================================================================================
Full implementation of WQU Financial Markets M4, Lessons 1-4:

  Lesson 1: Leverage  -  margin accounts, borrowing to amplify positions
  Lesson 2: Options   -  calls, puts, payoffs, intrinsic/time value, Greeks
  Lesson 3: Non-linearity & Convexity  -  why leverage + curvature = danger
  Lesson 4: Real-world crises  -  LTCM 1998, 2008, GameStop 2021

Every function returns plain-language insights. No jargon left unexplained.
This is a real financial application, not a formula showcase.
"""

import numpy as np
import math
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from scipy.stats import norm


# ============================================================================
# SHARED DATA MODELS
# ============================================================================

@dataclass
class LeveragedPosition:
    """
    Represents any position funded partly with borrowed money.

    equity_invested  : money YOU put in (your own cash)
    total_position   : full size of the bet (your cash + borrowed)
    asset_price      : current price of what you bought
    borrowed_amount  : money borrowed from broker or bank
    interest_rate    : annual interest on the loan (0.05 = 5%)
    """
    equity_invested: float
    total_position: float
    asset_price: float
    interest_rate: float = 0.05
    borrowed_amount: float = field(init=False)
    leverage_ratio: float = field(init=False)

    def __post_init__(self):
        if self.equity_invested <= 0:
            raise ValueError("Equity invested must be positive")
        if self.total_position < self.equity_invested:
            raise ValueError("Total position cannot be less than equity invested")
        self.borrowed_amount = self.total_position - self.equity_invested
        self.leverage_ratio = self.total_position / self.equity_invested


@dataclass
class OptionContract:
    """
    Represents a single option contract (call or put).

    underlying_price : current market price of the stock
    strike_price     : price at which option can be exercised
    time_to_expiry   : years until expiry (0.5 = 6 months)
    volatility       : annualised volatility of the stock (0.20 = 20%)
    risk_free_rate   : current risk-free rate (0.04 = 4%)
    option_type      : 'call' or 'put'
    contracts        : number of contracts (1 contract = 100 shares)
    """
    underlying_price: float
    strike_price: float
    time_to_expiry: float
    volatility: float
    risk_free_rate: float
    option_type: str       # 'call' or 'put'
    contracts: int = 1

    def __post_init__(self):
        if self.option_type not in ('call', 'put'):
            raise ValueError("option_type must be 'call' or 'put'")
        if self.time_to_expiry < 0:
            raise ValueError("time_to_expiry cannot be negative")
        if self.volatility <= 0:
            raise ValueError("volatility must be positive")


# ============================================================================
# LESSON 1: LEVERAGE
# ============================================================================

class LeverageCalculator:
    """
    Leverage means using borrowed money to make a bigger bet than your
    own cash allows. It multiplies BOTH gains AND losses by the same factor.

    A 5x leveraged position means you control $5 of assets for every $1
    you own. A 10% move in the asset becomes a 50% move in your money.
    """

    @staticmethod
    def leverage_ratio(total_position: float, equity: float) -> float:
        """
        Leverage Ratio = Total Position Size / Your Own Money

        Example: You have $10,000. You borrow $40,000. Total = $50,000.
        Leverage ratio = $50,000 / $10,000 = 5x
        """
        if equity <= 0:
            raise ValueError("Equity must be positive")
        return total_position / equity

    @staticmethod
    def leveraged_return(
        asset_return: float,
        leverage_ratio: float,
        interest_rate: float,
        holding_period_years: float = 1.0
    ) -> Dict[str, Any]:
        """
        Leveraged Return = (Asset Return x Leverage) - (Borrowing Cost)

        The borrowing cost is interest on the loan. You pay it regardless
        of whether your trade makes money.

        Args:
            asset_return        : how much the underlying asset moved (0.10 = 10%)
            leverage_ratio      : how much leverage you used (5 = 5x)
            interest_rate       : annual interest on borrowed money
            holding_period_years: how long you held the position

        Returns full breakdown with plain-language explanation.
        """
        gross_return = asset_return * leverage_ratio
        borrowing_fraction = (leverage_ratio - 1) / leverage_ratio
        interest_cost = interest_rate * borrowing_fraction * holding_period_years
        net_return = gross_return - interest_cost

        direction = "gained" if net_return > 0 else "lost"
        asset_direction = "rose" if asset_return > 0 else "fell"

        return {
            "asset_return_pct": asset_return * 100,
            "leverage_ratio": leverage_ratio,
            "gross_leveraged_return_pct": gross_return * 100,
            "interest_cost_pct": interest_cost * 100,
            "net_leveraged_return_pct": net_return * 100,
            "amplification_factor": abs(net_return / asset_return) if asset_return != 0 else None,
            "plain_english": (
                f"The asset {asset_direction} {abs(asset_return)*100:.1f}%. "
                f"With {leverage_ratio:.1f}x leverage, you {direction} "
                f"{abs(net_return)*100:.1f}% on your own money after paying "
                f"{interest_cost*100:.2f}% in interest. "
                f"Leverage turned a {abs(asset_return)*100:.1f}% market move "
                f"into a {abs(net_return)*100:.1f}% move on your capital."
            )
        }

    @staticmethod
    def margin_call_price(position: LeveragedPosition, maintenance_margin: float = 0.25) -> Dict[str, Any]:
        """
        Margin Call Price: the asset price at which your broker forces you to
        add cash or close your position.

        Maintenance margin = minimum equity you must keep as a fraction of
        total position. Typically 25% for stocks, can be much higher for other assets.

        Formula:
            Margin call price = Purchase Price x (1 - Initial Margin) / (1 - Maintenance Margin)

        Where Initial Margin = Your Equity / Total Position
        """
        initial_margin = position.equity_invested / position.total_position
        shares = position.total_position / position.asset_price

        # Price at which equity falls to maintenance margin level
        margin_call_price = position.asset_price * (1 - initial_margin) / (1 - maintenance_margin)

        price_drop_to_call = (position.asset_price - margin_call_price) / position.asset_price
        current_margin = position.equity_invested / position.total_position

        return {
            "current_price": position.asset_price,
            "margin_call_price": round(margin_call_price, 4),
            "price_drop_to_margin_call_pct": price_drop_to_call * 100,
            "current_margin_pct": current_margin * 100,
            "maintenance_margin_pct": maintenance_margin * 100,
            "borrowed_amount": position.borrowed_amount,
            "leverage_ratio": position.leverage_ratio,
            "shares_held": shares,
            "plain_english": (
                f"You are using {position.leverage_ratio:.1f}x leverage. "
                f"The asset only needs to fall {price_drop_to_call*100:.1f}% "
                f"from ${position.asset_price:.2f} to ${margin_call_price:.2f} "
                f"before your broker calls you to add more cash or forces you out. "
                f"You are currently holding {current_margin*100:.1f}% of your own "
                f"money in this trade, and the broker requires at least "
                f"{maintenance_margin*100:.0f}%."
            )
        }

    @staticmethod
    def liquidation_scenarios(
        position: LeveragedPosition,
        price_changes: List[float]
    ) -> Dict[str, Any]:
        """
        Show what happens to your money at multiple price outcomes.
        Demonstrates how leverage turns small market moves into large personal gains/losses.
        """
        shares = position.total_position / position.asset_price
        scenarios = []

        for pct_change in price_changes:
            new_price = position.asset_price * (1 + pct_change)
            new_total_value = shares * new_price
            new_equity = new_total_value - position.borrowed_amount
            equity_return = (new_equity - position.equity_invested) / position.equity_invested
            is_wiped_out = new_equity <= 0

            scenarios.append({
                "asset_change_pct": pct_change * 100,
                "new_asset_price": round(new_price, 2),
                "new_portfolio_value": round(new_total_value, 2),
                "your_equity": round(max(new_equity, 0), 2),
                "your_return_pct": equity_return * 100 if not is_wiped_out else -100,
                "wiped_out": is_wiped_out,
                "label": (
                    "TOTAL LOSS - Position wiped out" if is_wiped_out
                    else ("Profit" if equity_return > 0 else "Loss")
                )
            })

        max_loss_scenario = min(scenarios, key=lambda x: x["your_return_pct"])

        return {
            "leverage_ratio": position.leverage_ratio,
            "initial_equity": position.equity_invested,
            "borrowed": position.borrowed_amount,
            "total_position": position.total_position,
            "scenarios": scenarios,
            "key_risk": (
                f"With {position.leverage_ratio:.1f}x leverage, a "
                f"{abs(max_loss_scenario['asset_change_pct']):.1f}% market drop "
                f"turns into a {abs(max_loss_scenario['your_return_pct']):.1f}% "
                f"hit on your money. Leverage amplifies losses just as fast as gains."
            )
        }

    @staticmethod
    def cost_of_carry_analysis(
        position: LeveragedPosition,
        expected_return: float,
        holding_periods: List[float]
    ) -> Dict[str, Any]:
        """
        Cost of Carry: how the interest bill eats into your returns over time.

        Even if the trade goes your way, you are paying daily interest.
        Long-term leveraged positions must generate enough return to cover
        the cost of borrowing, or they destroy value.
        """
        borrow_rate = position.interest_rate
        leverage = position.leverage_ratio
        borrowed_fraction = (leverage - 1) / leverage

        results = []
        for years in holding_periods:
            interest_paid = position.borrowed_amount * borrow_rate * years
            gross_gain = position.total_position * expected_return * years
            net_gain = gross_gain - interest_paid
            breakeven_asset_return = (interest_paid / position.total_position) / years

            results.append({
                "holding_period_years": years,
                "interest_paid": round(interest_paid, 2),
                "gross_gain_if_expected": round(gross_gain, 2),
                "net_gain_after_interest": round(net_gain, 2),
                "breakeven_asset_return_pct": breakeven_asset_return * 100,
                "plain_english": (
                    f"Holding {years:.1f} year(s): You pay ${interest_paid:,.2f} "
                    f"in interest. The asset must return at least "
                    f"{breakeven_asset_return*100:.2f}% per year just to break even."
                )
            })

        return {
            "position_size": position.total_position,
            "borrowed": position.borrowed_amount,
            "interest_rate_pct": borrow_rate * 100,
            "leverage_ratio": leverage,
            "expected_asset_return_pct": expected_return * 100,
            "holding_period_analysis": results,
            "warning": (
                "The longer you hold a leveraged position, the more interest you "
                "accumulate. If the asset stagnates while you hold, the loan eats "
                "your capital even with no market loss."
            )
        }


class MarginAccountSimulator:
    """
    Simulates a margin account over time: tracks equity, maintenance margin,
    forced liquidations, and running interest charges.

    This is how professional traders think about their book daily.
    """

    @staticmethod
    def simulate_daily_pnl(
        initial_equity: float,
        leverage: float,
        daily_returns: List[float],
        interest_rate: float = 0.05,
        maintenance_margin: float = 0.25
    ) -> Dict[str, Any]:
        """
        Day-by-day simulation of a leveraged account.
        Shows how equity erodes or grows with daily market moves.
        """
        borrowed = initial_equity * (leverage - 1)
        position_size = initial_equity * leverage
        daily_interest = interest_rate / 252

        days = []
        equity = initial_equity
        position = position_size
        margin_calls = 0
        forced_liquidations = 0
        cumulative_interest = 0.0

        for i, daily_ret in enumerate(daily_returns):
            pnl = position * daily_ret
            interest = borrowed * daily_interest
            cumulative_interest += interest

            equity = equity + pnl - interest
            position = position * (1 + daily_ret)
            borrowed = position - equity

            current_margin = equity / position if position > 0 else 0
            margin_call_triggered = current_margin < maintenance_margin and equity > 0

            if equity <= 0:
                forced_liquidations += 1
                status = "LIQUIDATED"
            elif margin_call_triggered:
                margin_calls += 1
                status = "MARGIN CALL"
            else:
                status = "OK"

            days.append({
                "day": i + 1,
                "daily_return_pct": daily_ret * 100,
                "equity": round(equity, 2),
                "position_size": round(position, 2),
                "margin_ratio_pct": round(current_margin * 100, 2),
                "daily_interest_paid": round(interest, 4),
                "cumulative_interest_paid": round(cumulative_interest, 2),
                "status": status
            })

            if equity <= 0:
                break

        final_equity = max(equity, 0)
        total_return = (final_equity - initial_equity) / initial_equity

        return {
            "initial_equity": initial_equity,
            "leverage": leverage,
            "days_simulated": len(days),
            "final_equity": round(final_equity, 2),
            "total_return_pct": total_return * 100,
            "margin_calls": margin_calls,
            "forced_liquidations": forced_liquidations,
            "total_interest_paid": round(cumulative_interest, 2),
            "day_by_day": days,
            "summary": (
                f"Over {len(days)} days with {leverage:.1f}x leverage: "
                f"your account went from ${initial_equity:,.0f} to ${final_equity:,.2f} "
                f"({total_return*100:+.1f}%). You paid ${cumulative_interest:,.2f} in "
                f"interest and faced {margin_calls} margin call(s)."
            )
        }


# ============================================================================
# LESSON 2: OPTIONS
# ============================================================================

class BlackScholesPricer:
    """
    Black-Scholes model: the industry standard for pricing options.

    An option gives you the RIGHT but not the OBLIGATION to buy or sell
    an asset at a fixed price on or before a future date.

    Call option: right to BUY at the strike price
    Put option:  right to SELL at the strike price

    You pay a premium upfront. That's the most you can lose as a buyer.
    As a seller (writer), your losses can be unlimited on calls.
    """

    @staticmethod
    def _d1_d2(
        S: float, K: float, T: float, r: float, sigma: float
    ) -> Tuple[float, float]:
        """
        Compute d1 and d2 - the two probability-adjusted inputs to Black-Scholes.

        d1 captures the likelihood the option expires in-the-money adjusted for drift.
        d2 is d1 reduced by one standard deviation of uncertainty over the remaining time.
        """
        if T <= 0:
            raise ValueError("Time to expiry must be positive for Black-Scholes pricing")
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        return d1, d2

    @staticmethod
    def price(option: OptionContract) -> Dict[str, Any]:
        """
        Black-Scholes option price.

        Call price = S × N(d1) - K × e^(-rT) × N(d2)
        Put price  = K × e^(-rT) × N(-d2) - S × N(-d1)

        Returns both the price and an explanation any investor can understand.
        """
        S = option.underlying_price
        K = option.strike_price
        T = option.time_to_expiry
        r = option.risk_free_rate
        sigma = option.volatility

        if T == 0:
            # Expiry payoff
            if option.option_type == 'call':
                price = max(S - K, 0)
            else:
                price = max(K - S, 0)
            return {"option_price": price, "expired": True}

        d1, d2 = BlackScholesPricer._d1_d2(S, K, T, r, sigma)

        if option.option_type == 'call':
            price = S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

        intrinsic = max(S - K, 0) if option.option_type == 'call' else max(K - S, 0)
        time_value = price - intrinsic
        total_cost = price * 100 * option.contracts  # 100 shares per contract

        moneyness = S / K
        if moneyness > 1.02 and option.option_type == 'call':
            money_label = "In-the-Money (profitable if exercised now)"
        elif moneyness < 0.98 and option.option_type == 'call':
            money_label = "Out-of-the-Money (not profitable to exercise yet)"
        else:
            money_label = "At-the-Money (roughly at the breakeven strike)"

        if option.option_type == 'put':
            if moneyness < 0.98:
                money_label = "In-the-Money (profitable if exercised now)"
            elif moneyness > 1.02:
                money_label = "Out-of-the-Money (not profitable to exercise yet)"

        return {
            "option_type": option.option_type,
            "option_price_per_share": round(price, 4),
            "total_contract_cost": round(total_cost, 2),
            "intrinsic_value": round(intrinsic, 4),
            "time_value": round(time_value, 4),
            "moneyness": money_label,
            "d1": round(d1, 4),
            "d2": round(d2, 4),
            "inputs": {
                "stock_price": S,
                "strike_price": K,
                "months_to_expiry": round(T * 12, 1),
                "volatility_pct": sigma * 100,
                "risk_free_rate_pct": r * 100
            },
            "plain_english": (
                f"This {option.option_type} option costs ${price:.2f} per share "
                f"(${total_cost:.2f} total for {option.contracts} contract(s) of 100 shares). "
                f"${intrinsic:.2f} of that is the option's real value today, "
                f"and ${time_value:.2f} is what you pay for future potential (time value). "
                f"Status: {money_label}. "
                f"If the stock stays flat, you lose the entire ${total_cost:.2f} at expiry."
            )
        }

    @staticmethod
    def payoff_at_expiry(option: OptionContract, final_prices: List[float]) -> Dict[str, Any]:
        """
        Option payoff table at different stock prices at expiry.
        Shows the exact profit/loss for a buyer at each scenario.
        """
        premium = BlackScholesPricer.price(option)["option_price_per_share"]
        payoffs = []

        for final_price in final_prices:
            if option.option_type == 'call':
                intrinsic = max(final_price - option.strike_price, 0)
            else:
                intrinsic = max(option.strike_price - final_price, 0)

            net_profit = (intrinsic - premium) * 100 * option.contracts

            payoffs.append({
                "stock_price_at_expiry": final_price,
                "intrinsic_value": round(intrinsic, 2),
                "net_profit_loss": round(net_profit, 2),
                "outcome": (
                    "Profit" if net_profit > 0
                    else ("Break-even" if net_profit == 0 else "Loss")
                )
            })

        breakeven = (
            option.strike_price + premium if option.option_type == 'call'
            else option.strike_price - premium
        )

        return {
            "option_type": option.option_type,
            "premium_paid": round(premium, 4),
            "breakeven_stock_price": round(breakeven, 4),
            "max_loss": round(-premium * 100 * option.contracts, 2),
            "payoff_table": payoffs,
            "plain_english": (
                f"You paid ${premium:.2f} per share. The stock needs to reach "
                f"${breakeven:.2f} at expiry just to break even. "
                f"The most you can lose is ${abs(premium * 100 * option.contracts):.2f} "
                f"(your premium). "
                f"{'Your upside is unlimited if the stock keeps rising.' if option.option_type == 'call' else 'Your profit is capped at the strike price (stock cannot go below zero).'}"
            )
        }


class OptionGreeks:
    """
    The Greeks measure how sensitive an option's price is to changes in
    market conditions. They are the dashboard every options trader watches.

    Delta:   how much the option moves per $1 move in the stock
    Gamma:   how fast Delta changes (the non-linearity risk)
    Theta:   how much value the option loses each day just from time passing
    Vega:    how much the option moves per 1% change in volatility
    Rho:     how much the option moves per 1% change in interest rates
    """

    @staticmethod
    def calculate_all(option: OptionContract) -> Dict[str, Any]:
        """
        Calculate all five Greeks for an option and explain each one
        in terms of what it means for a real investor.
        """
        S = option.underlying_price
        K = option.strike_price
        T = option.time_to_expiry
        r = option.risk_free_rate
        sigma = option.volatility

        if T <= 0:
            return {"error": "Greeks are not meaningful at expiry"}

        d1, d2 = BlackScholesPricer._d1_d2(S, K, T, r, sigma)
        nd1 = norm.pdf(d1)

        if option.option_type == 'call':
            delta = norm.cdf(d1)
            rho = K * T * math.exp(-r * T) * norm.cdf(d2) / 100
            theta = (
                -(S * nd1 * sigma) / (2 * math.sqrt(T))
                - r * K * math.exp(-r * T) * norm.cdf(d2)
            ) / 365
        else:
            delta = norm.cdf(d1) - 1
            rho = -K * T * math.exp(-r * T) * norm.cdf(-d2) / 100
            theta = (
                -(S * nd1 * sigma) / (2 * math.sqrt(T))
                + r * K * math.exp(-r * T) * norm.cdf(-d2)
            ) / 365

        gamma = nd1 / (S * sigma * math.sqrt(T))
        vega = S * nd1 * math.sqrt(T) / 100

        return {
            "delta": round(delta, 4),
            "gamma": round(gamma, 6),
            "theta_per_day": round(theta, 4),
            "vega_per_1pct_vol": round(vega, 4),
            "rho_per_1pct_rate": round(rho, 4),
            "plain_english": {
                "delta": (
                    f"Delta = {delta:.2f}. For every $1 the stock moves, "
                    f"your option moves ${abs(delta):.2f}. "
                    f"{'You behave like owning ' + str(round(abs(delta)*100)) + ' shares.' if option.option_type == 'call' else 'You benefit ' + str(round(abs(delta)*100)) + 'c for every $1 the stock falls.'}"
                ),
                "gamma": (
                    f"Gamma = {gamma:.4f}. Your Delta is not static. "
                    f"As the stock moves, Delta shifts by {gamma:.4f} per $1 move. "
                    f"High Gamma means your risk profile changes quickly. "
                    f"This is the non-linearity that makes options dangerous near expiry."
                ),
                "theta": (
                    f"Theta = ${abs(theta):.4f}/day. Time is working against you. "
                    f"You lose ${abs(theta):.4f} per share every single day just from "
                    f"time passing, even if nothing else changes. "
                    f"Over 30 days: ${abs(theta*30):.2f} per share in pure time decay."
                ),
                "vega": (
                    f"Vega = ${vega:.4f} per 1% vol move. If market fear spikes and "
                    f"volatility jumps 5%, your option gains ${vega*5:.2f} per share "
                    f"in value even if the stock price stays flat."
                ),
                "rho": (
                    f"Rho = ${abs(rho):.4f} per 1% rate move. "
                    f"Interest rate changes matter for long-dated options. "
                    f"Rho is usually the least important Greek for short-term options."
                )
            }
        }

    @staticmethod
    def delta_profile(option: OptionContract, stock_price_range: List[float]) -> Dict[str, Any]:
        """
        Shows how Delta changes across a range of stock prices.
        Visualises the non-linear nature of option risk.

        This is crucial: when you buy options, your exposure (Delta) to the
        market changes as prices move. Unlike owning shares, the risk is
        always shifting.
        """
        profile = []
        base_option = OptionContract(
            underlying_price=option.underlying_price,
            strike_price=option.strike_price,
            time_to_expiry=option.time_to_expiry,
            volatility=option.volatility,
            risk_free_rate=option.risk_free_rate,
            option_type=option.option_type
        )

        for price in stock_price_range:
            temp_option = OptionContract(
                underlying_price=price,
                strike_price=option.strike_price,
                time_to_expiry=option.time_to_expiry,
                volatility=option.volatility,
                risk_free_rate=option.risk_free_rate,
                option_type=option.option_type
            )
            greeks = OptionGreeks.calculate_all(temp_option)
            bs_price = BlackScholesPricer.price(temp_option)

            profile.append({
                "stock_price": price,
                "option_price": bs_price.get("option_price_per_share", 0),
                "delta": greeks.get("delta", 0),
                "gamma": greeks.get("gamma", 0)
            })

        return {
            "option_type": option.option_type,
            "strike_price": option.strike_price,
            "delta_profile": profile,
            "key_insight": (
                "Notice how Delta moves from near 0 (far out-of-the-money) "
                "to near 1 (deep in-the-money). This S-curve shape IS the "
                "non-linearity of options. A stock with linear payoff has "
                "constant Delta of 1. Options never have constant Delta."
            )
        }


class OptionStrategyAnalyser:
    """
    Real-world option strategies that investors actually use.
    Each strategy has a specific market view and defined risk profile.
    """

    @staticmethod
    def covered_call(
        shares_owned: int,
        purchase_price: float,
        current_price: float,
        call_option: OptionContract
    ) -> Dict[str, Any]:
        """
        Covered Call: You own shares AND sell call options against them.

        Why do investors do this? To earn income (the premium) in exchange
        for capping their upside. If you think the stock won't rise much,
        you collect cash now and give away the big gains.
        """
        call_price = BlackScholesPricer.price(call_option)
        premium_received = call_price["option_price_per_share"] * 100 * call_option.contracts
        max_profit = (
            (call_option.strike_price - current_price) * shares_owned + premium_received
        )
        breakeven = current_price - call_price["option_price_per_share"]
        unrealised_pnl = (current_price - purchase_price) * shares_owned

        return {
            "strategy": "Covered Call",
            "shares_owned": shares_owned,
            "current_stock_value": round(current_price * shares_owned, 2),
            "unrealised_stock_pnl": round(unrealised_pnl, 2),
            "premium_received": round(premium_received, 2),
            "max_profit_if_stock_stays_below_strike": round(max_profit, 2),
            "breakeven_stock_price": round(breakeven, 4),
            "upside_cap": call_option.strike_price,
            "plain_english": (
                f"You own {shares_owned} shares worth ${current_price * shares_owned:,.2f}. "
                f"By selling call options, you immediately pocket ${premium_received:.2f} in cash. "
                f"The trade-off: if the stock rises above ${call_option.strike_price:.2f}, "
                f"you must sell your shares at that price and miss further gains. "
                f"Best case: stock stays below ${call_option.strike_price:.2f}, "
                f"you keep the premium and your shares. "
                f"Worst case: stock crashes - the premium only slightly softens your loss."
            )
        }

    @staticmethod
    def protective_put(
        shares_owned: int,
        purchase_price: float,
        current_price: float,
        put_option: OptionContract
    ) -> Dict[str, Any]:
        """
        Protective Put: You own shares AND buy put options as insurance.

        Think of it like buying home insurance. You pay a premium.
        If nothing bad happens, the premium is wasted. But if the stock
        crashes, you are protected below the strike price.
        """
        put_price = BlackScholesPricer.price(put_option)
        insurance_cost = put_price["option_price_per_share"] * 100 * put_option.contracts
        floor_value = put_option.strike_price * shares_owned - insurance_cost
        max_loss = (current_price - put_option.strike_price) * shares_owned + insurance_cost
        breakeven = current_price + put_price["option_price_per_share"]

        return {
            "strategy": "Protective Put",
            "shares_owned": shares_owned,
            "current_stock_value": round(current_price * shares_owned, 2),
            "insurance_premium_paid": round(insurance_cost, 2),
            "floor_portfolio_value": round(floor_value, 2),
            "max_loss_before_put": round((current_price - put_option.strike_price) * shares_owned, 2),
            "max_loss_with_put": round(max_loss, 2),
            "protection_activated_below": put_option.strike_price,
            "breakeven_stock_price": round(breakeven, 4),
            "plain_english": (
                f"You are paying ${insurance_cost:.2f} to protect {shares_owned} shares. "
                f"If the stock falls below ${put_option.strike_price:.2f}, "
                f"your put option covers the losses below that level. "
                f"Without the put, a crash to zero would cost you "
                f"${current_price * shares_owned:,.2f}. "
                f"With the put, your absolute worst case is a loss of ${max_loss:,.2f}. "
                f"You need the stock to rise above ${breakeven:.2f} just to break even "
                f"after paying for the insurance."
            )
        }

    @staticmethod
    def straddle_analysis(
        call_option: OptionContract,
        put_option: OptionContract
    ) -> Dict[str, Any]:
        """
        Long Straddle: Buy both a call AND a put at the same strike.

        You profit when the stock makes a BIG move in EITHER direction.
        You lose when the stock barely moves.

        Used before earnings announcements, court rulings, or any event
        where you know something big will happen but not which way.
        """
        call_price = BlackScholesPricer.price(call_option)["option_price_per_share"]
        put_price = BlackScholesPricer.price(put_option)["option_price_per_share"]
        total_premium = (call_price + put_price) * 100

        upper_breakeven = call_option.strike_price + call_price + put_price
        lower_breakeven = put_option.strike_price - call_price - put_price

        return {
            "strategy": "Long Straddle",
            "call_premium": round(call_price, 4),
            "put_premium": round(put_price, 4),
            "total_cost": round(total_premium, 2),
            "upper_breakeven": round(upper_breakeven, 2),
            "lower_breakeven": round(lower_breakeven, 2),
            "max_loss": round(total_premium, 2),
            "profit_zone": f"Stock below ${lower_breakeven:.2f} OR above ${upper_breakeven:.2f}",
            "plain_english": (
                f"You pay ${total_premium:.2f} total for a bet on BIG movement. "
                f"You win if the stock either rises above ${upper_breakeven:.2f} "
                f"or falls below ${lower_breakeven:.2f}. "
                f"If the stock barely moves, you lose the full ${total_premium:.2f}. "
                f"Classic use case: buy a straddle before an earnings report when "
                f"you expect a massive move but cannot predict the direction."
            )
        }


# ============================================================================
# LESSON 3: NON-LINEARITY & CONVEXITY
# ============================================================================

class ConvexityAnalysis:
    """
    Non-linearity means the relationship between cause and effect is curved,
    not straight. In finance this matters enormously:

    Linear: shares, bonds (approximately). A 1% move costs you roughly 1%.
    Non-linear: options, leveraged products. A 1% move can cost you 10%,
                or gain you 50%, depending on where you started.

    Convexity is the GOOD version of non-linearity:
    - You gain MORE than you lose for equal-sized market moves
    - Bonds with high convexity: price rises MORE when rates fall than
      it falls when rates rise by the same amount

    Concavity is the BAD version:
    - You lose MORE than you gain for equal-sized market moves
    - Sold options, leveraged products in volatile markets
    """

    @staticmethod
    def option_nonlinearity_demo(
        option: OptionContract,
        stock_moves: List[float]
    ) -> Dict[str, Any]:
        """
        Demonstrates non-linearity: compares what a stock position would
        return vs what the option returns for the same stock moves.

        This is the core lesson: buying options gives you asymmetric payoffs.
        Your upside is large, your downside is fixed to the premium paid.
        """
        base_price = BlackScholesPricer.price(option)
        base_option_price = base_price["option_price_per_share"]

        results = []
        for move in stock_moves:
            new_stock_price = option.underlying_price * (1 + move)
            new_option = OptionContract(
                underlying_price=new_stock_price,
                strike_price=option.strike_price,
                time_to_expiry=option.time_to_expiry,
                volatility=option.volatility,
                risk_free_rate=option.risk_free_rate,
                option_type=option.option_type
            )
            new_option_price = BlackScholesPricer.price(new_option)["option_price_per_share"]
            option_return = (new_option_price - base_option_price) / base_option_price if base_option_price > 0 else 0

            results.append({
                "stock_move_pct": move * 100,
                "stock_return_pct": move * 100,
                "option_price_before": round(base_option_price, 4),
                "option_price_after": round(new_option_price, 4),
                "option_return_pct": round(option_return * 100, 2),
                "leverage_effect": round(option_return / move, 2) if move != 0 else None,
                "note": (
                    f"Stock moved {move*100:+.1f}%, option moved {option_return*100:+.1f}% "
                    f"{'(options amplify gains AND losses)' if abs(option_return) > abs(move) else ''}"
                )
            })

        return {
            "underlying_price": option.underlying_price,
            "strike_price": option.strike_price,
            "option_type": option.option_type,
            "base_option_price": round(base_option_price, 4),
            "scenarios": results,
            "nonlinearity_insight": (
                "The option does NOT move in a straight line with the stock. "
                "As the stock rises and the call moves deeper in-the-money, "
                "each additional dollar of stock gain produces MORE than a dollar "
                "of option gain. This curve is convexity - and it is why options "
                "can turn a 10% stock move into a 200% option return."
            )
        }

    @staticmethod
    def bond_convexity(
        face_value: float,
        coupon_rate: float,
        yield_to_maturity: float,
        maturity_years: int,
        yield_changes: List[float]
    ) -> Dict[str, Any]:
        """
        Bond Convexity: Bonds are non-linear instruments too.

        Duration gives the LINEAR approximation of bond price change.
        Convexity is the CORRECTION for the curvature.

        Full price change = -Duration x yield_change + 0.5 x Convexity x yield_change^2

        Why it matters: When yields fall sharply, bonds with higher convexity
        rise MORE than duration predicts. When yields rise, they fall LESS.
        Convexity is always good for the bondholder.
        """
        periods = maturity_years * 2  # semi-annual
        period_coupon = (coupon_rate * face_value) / 2
        period_yield = yield_to_maturity / 2

        def bond_price(y_period: float) -> float:
            price = 0.0
            for t in range(1, periods + 1):
                price += period_coupon / (1 + y_period) ** t
            price += face_value / (1 + y_period) ** periods
            return price

        current_price = bond_price(period_yield)

        # Modified Duration
        pv_weighted = 0.0
        for t in range(1, periods + 1):
            pv_weighted += (t / 2) * period_coupon / (1 + period_yield) ** t
        pv_weighted += (periods / 2) * face_value / (1 + period_yield) ** periods
        mac_duration = pv_weighted / current_price
        mod_duration = mac_duration / (1 + period_yield)

        # Convexity
        convexity = 0.0
        for t in range(1, periods + 1):
            cf = period_coupon if t < periods else (period_coupon + face_value)
            convexity += (t * (t + 1) * cf) / (1 + period_yield) ** (t + 2)
        convexity = convexity / (current_price * 4)

        scenarios = []
        for dy in yield_changes:
            # Linear approximation (Duration only)
            linear_pct = -mod_duration * dy
            # Full convexity adjustment
            convexity_pct = 0.5 * convexity * dy ** 2
            full_pct = linear_pct + convexity_pct

            new_price_full = current_price * (1 + full_pct)
            actual_price = bond_price(period_yield + dy / 2)

            scenarios.append({
                "yield_change_bps": dy * 10000,
                "price_change_duration_only_pct": round(linear_pct * 100, 4),
                "convexity_adjustment_pct": round(convexity_pct * 100, 4),
                "full_price_change_pct": round(full_pct * 100, 4),
                "actual_new_price": round(actual_price, 4),
                "note": (
                    f"Duration alone predicts {linear_pct*100:.2f}% change. "
                    f"Convexity adds {convexity_pct*100:.4f}% on top. "
                    f"The convexity bonus always helps: prices rise more than "
                    f"duration says when yields fall, and fall less when yields rise."
                )
            })

        return {
            "bond": {
                "face_value": face_value,
                "coupon_rate_pct": coupon_rate * 100,
                "yield_to_maturity_pct": yield_to_maturity * 100,
                "maturity_years": maturity_years,
                "current_price": round(current_price, 4)
            },
            "risk_metrics": {
                "macaulay_duration_years": round(mac_duration, 4),
                "modified_duration": round(mod_duration, 4),
                "convexity": round(convexity, 4)
            },
            "yield_scenarios": scenarios,
            "plain_english": (
                f"This bond has a Modified Duration of {mod_duration:.2f}. "
                f"That means a 1% rise in interest rates costs you roughly "
                f"{mod_duration:.2f}% in bond value. "
                f"But because of convexity ({convexity:.2f}), the ACTUAL loss "
                f"is a little less than duration predicts - and the gain when "
                f"rates fall is a little MORE. Convexity is always on your side as a bondholder."
            )
        }

    @staticmethod
    def gamma_pnl_analysis(option: OptionContract, daily_moves: List[float]) -> Dict[str, Any]:
        """
        Gamma P&L: How non-linearity creates real money (or loses it) daily.

        If you own an option (long gamma), big moves in either direction
        make you money because of convexity. Small moves hurt you (theta decay).

        If you have sold an option (short gamma), you collect premium but
        get hurt badly when markets make large moves.

        Gamma P&L = 0.5 x Gamma x (Daily Move in $)^2

        This formula shows why volatile markets destroy option sellers
        and reward option buyers.
        """
        greeks = OptionGreeks.calculate_all(option)
        gamma = greeks["gamma"]
        delta = greeks["delta"]
        theta = greeks["theta_per_day"]
        base_price_result = BlackScholesPricer.price(option)
        option_price = base_price_result["option_price_per_share"]

        daily_results = []
        for move_pct in daily_moves:
            dollar_move = option.underlying_price * move_pct
            delta_pnl = delta * dollar_move
            gamma_pnl = 0.5 * gamma * (dollar_move ** 2)
            theta_cost = theta  # Daily decay
            total_pnl = (delta_pnl + gamma_pnl + theta_cost) * 100  # per contract

            daily_results.append({
                "stock_move_pct": move_pct * 100,
                "dollar_move": round(dollar_move, 4),
                "delta_pnl_per_share": round(delta_pnl, 4),
                "gamma_pnl_per_share": round(gamma_pnl, 4),
                "theta_cost_per_share": round(theta_cost, 4),
                "total_pnl_per_contract": round(total_pnl, 4),
                "insight": (
                    f"Stock moves {move_pct*100:+.1f}%: "
                    f"Delta makes/loses ${delta_pnl*100:.2f}, "
                    f"Gamma adds ${gamma_pnl*100:.2f} (always positive from convexity), "
                    f"Theta costs ${abs(theta_cost)*100:.2f}/day in time decay."
                )
            })

        return {
            "gamma": round(gamma, 6),
            "delta": round(delta, 4),
            "daily_theta_cost": round(theta, 4),
            "daily_scenarios": daily_results,
            "key_insight": (
                f"With Gamma of {gamma:.4f}, a $10 move in the stock "
                f"generates ${0.5 * gamma * 100:.4f} in Gamma P&L per share "
                f"regardless of direction. This is the power of convexity: "
                f"big moves make you money whether the stock goes up or down. "
                f"But you pay {abs(theta)*100:.4f} per day in time decay just to hold the option."
            )
        }


# ============================================================================
# LESSON 4: REAL-WORLD LEVERAGE CRISES
# ============================================================================

class LeverageCrisisAnalyser:
    """
    History's most important lesson: leverage that works in normal times
    can cause complete destruction in stressed markets.

    LTCM 1998: 25x leverage + crisis = $4.7B loss in weeks
    2008 Crisis: Banks at 30x leverage when housing collapsed
    GameStop 2021: Short sellers squeezed when Reddit traders pushed price up
    """

    @staticmethod
    def ltcm_style_collapse(
        initial_equity: float,
        leverage: float,
        initial_spread: float,
        stressed_spread: float,
        correlation_assumption: float = 0.10,
        actual_correlation: float = 0.95,
        position_size: float = 1e9
    ) -> Dict[str, Any]:
        """
        Replicates the LTCM collapse mechanics:

        LTCM bet that credit spreads between high-grade and low-grade bonds
        would CONVERGE (come closer together). They were right in normal times.
        But the Russia 1998 default caused ALL credit spreads to WIDEN simultaneously.

        Their model assumed correlations of ~0.10 between trades.
        The actual correlation in crisis was ~0.95.
        All their positions lost money at the same time.
        """
        normal_var_1pct = position_size * initial_spread * math.sqrt(correlation_assumption) * 2.33
        actual_loss = position_size * (stressed_spread - initial_spread) * actual_correlation

        leverage_amplified_loss = actual_loss * leverage
        equity_loss_pct = leverage_amplified_loss / (initial_equity * leverage) * 100

        return {
            "scenario": "LTCM-Style Convergence Trade Blowup (1998)",
            "setup": {
                "initial_equity_bn": initial_equity / 1e9,
                "leverage": leverage,
                "total_assets_bn": (initial_equity * leverage) / 1e9,
                "bet": "Credit spreads between investment-grade and junk bonds will converge"
            },
            "what_went_wrong": {
                "assumed_correlation_between_trades": correlation_assumption,
                "actual_crisis_correlation": actual_correlation,
                "correlation_multiplier": actual_correlation / correlation_assumption,
                "spread_widened_from_pct": initial_spread * 100,
                "spread_widened_to_pct": stressed_spread * 100
            },
            "financial_impact": {
                "model_predicted_max_loss": round(normal_var_1pct / 1e9, 2),
                "actual_loss_bn": round(actual_loss * actual_correlation / 1e9, 2),
                "equity_destroyed_pct": round(equity_loss_pct, 1)
            },
            "plain_english": (
                f"LTCM had {leverage}x leverage and $125B in assets on $4.7B equity. "
                f"Their risk model assumed their trades were mostly independent (correlation {correlation_assumption:.0%}). "
                f"When Russia defaulted, every trade moved against them simultaneously (actual correlation {actual_correlation:.0%}). "
                f"Leverage turned a moderate market disruption into a catastrophic loss. "
                f"The Federal Reserve had to organise a $3.65B bailout to prevent a wider financial collapse. "
                f"Lesson: Correlations that look low in calm markets spike to near 1.0 in crises. "
                f"High leverage means you have no time or room to wait for the trade to recover."
            )
        }

    @staticmethod
    def short_squeeze_mechanics(
        stock_ticker: str,
        shares_shorted: int,
        short_entry_price: float,
        squeeze_prices: List[float],
        float_shares_total: int,
        short_interest_pct: float,
        days_to_cover: float
    ) -> Dict[str, Any]:
        """
        Short Squeeze: what happens when too many people have borrowed and
        sold shares they do not own, and the price goes up instead of down.

        As price rises, short sellers lose money AND need to buy shares to
        cover (stop the bleeding). Their buying pushes the price up MORE,
        forcing other shorts to cover, creating a feedback loop.

        GameStop (GME) January 2021: Short interest was 140% of float.
        Reddit traders coordinated to buy, shorts were trapped.
        """
        results = []
        for price in squeeze_prices:
            loss_per_share = price - short_entry_price
            total_loss = loss_per_share * shares_shorted
            loss_pct_of_entry = (loss_per_share / short_entry_price) * 100
            collateral_needed = price * shares_shorted * 1.5  # 150% margin

            results.append({
                "stock_price": price,
                "loss_per_share": round(loss_per_share, 2),
                "total_loss": round(total_loss, 2),
                "return_on_short_pct": round(-loss_pct_of_entry, 2),
                "collateral_required": round(collateral_needed, 2),
                "status": "SEVERE LOSS" if loss_pct_of_entry > 50 else (
                    "LARGE LOSS" if loss_pct_of_entry > 20 else "MANAGEABLE"
                )
            })

        unlimited_loss_note = (
            "Unlike buying shares (max loss = 100%), short selling has UNLIMITED "
            "theoretical loss. A $10 stock you shorted can go to $500 (as GME did), "
            "meaning a 4900% loss on your short."
        )

        return {
            "scenario": f"Short Squeeze Analysis: {stock_ticker}",
            "short_position": {
                "shares_shorted": shares_shorted,
                "entry_price": short_entry_price,
                "total_short_exposure": round(short_entry_price * shares_shorted, 2)
            },
            "market_context": {
                "short_interest_pct_of_float": short_interest_pct,
                "days_to_cover": days_to_cover,
                "squeeze_risk": "EXTREME" if days_to_cover > 10 else (
                    "HIGH" if days_to_cover > 5 else "MODERATE"
                ),
                "gamestop_comparison": (
                    f"GME had 140% short interest and 3+ days to cover. "
                    f"{stock_ticker} has {short_interest_pct:.0f}% short interest "
                    f"and {days_to_cover:.1f} days to cover. "
                    f"{'Squeeze conditions are similar to GME.' if short_interest_pct > 50 else 'Lower risk of GME-style squeeze.'}"
                )
            },
            "loss_scenarios": results,
            "key_risks": unlimited_loss_note
        }

    @staticmethod
    def leverage_crisis_timeline() -> Dict[str, Any]:
        """
        Chronological map of leverage-driven financial crises.
        Shows the repeating pattern: leverage buildup, trigger event, collapse.
        """
        crises = [
            {
                "year": 1998,
                "name": "LTCM Collapse",
                "trigger": "Russian government debt default",
                "leverage_used": "25x",
                "loss": "$4.7 billion in weeks",
                "mechanism": "Correlation between supposedly independent trades spiked to near 1. All positions lost simultaneously.",
                "lesson": "Model correlations are not market correlations. In crisis, everything falls together."
            },
            {
                "year": 2007,
                "name": "Quant Fund Blow-Up (August 2007)",
                "trigger": "Subprime defaults began cascading",
                "leverage_used": "10-20x",
                "loss": "Major quant funds lost 20-30% in days",
                "mechanism": "Many funds held similar positions. One deleveraging forced others to sell the same assets, amplifying the drop.",
                "lesson": "Strategy crowding + leverage = flash crashes when anyone needs to sell."
            },
            {
                "year": 2008,
                "name": "Global Financial Crisis",
                "trigger": "Lehman Brothers collapse",
                "leverage_used": "30-40x at major banks",
                "loss": "$11 trillion in US household wealth destroyed",
                "mechanism": "Banks used 30x leverage on mortgage-backed securities. 3% loss wiped out entire equity buffers.",
                "lesson": "With 30x leverage, even a 3% loss in your assets means you are insolvent. No buffer exists."
            },
            {
                "year": 2021,
                "name": "GameStop Short Squeeze",
                "trigger": "Reddit WallStreetBets coordination",
                "leverage_used": "Short interest 140% of float",
                "loss": "Melvin Capital lost 53% in January alone",
                "mechanism": "Retail traders bought heavily-shorted stocks. Shorts needed to buy shares to close positions. Their buying pushed prices higher, forcing more covering.",
                "lesson": "Short selling is leveraged by nature. When the trade goes wrong, there is no ceiling on losses."
            },
            {
                "year": 2022,
                "name": "Crypto Leverage Cascade",
                "trigger": "Luna/UST stablecoin collapse",
                "leverage_used": "10-100x on some platforms",
                "loss": "$2 trillion in crypto market cap erased",
                "mechanism": "Liquidations from leveraged long positions created forced selling which crashed prices further, triggering more liquidations.",
                "lesson": "In illiquid markets, forced liquidations from leverage can move prices 50-90% in days."
            }
        ]

        return {
            "crises": crises,
            "universal_pattern": [
                "1. Long period of calm builds confidence",
                "2. Investors add leverage because returns look certain",
                "3. Unexpected event breaks the assumption the trade was built on",
                "4. Correlation of all trades spikes to near 1 in the panic",
                "5. Forced selling begins - leverage means no time to wait",
                "6. Selling pushes prices further down, triggering more selling",
                "7. Losses exceed initial capital - margin calls force closure",
                "8. Surviving players reduce leverage, causing further market disruption"
            ],
            "survival_rules": [
                "Never use leverage so high that a 2-standard-deviation move wipes you out",
                "Stress test your correlations - in crisis, they all go to 1",
                "Always know your liquidation price before entering the trade",
                "Keep dry powder (cash) to survive until the trade recovers",
                "The edge in your trade must be large enough to survive borrowing costs"
            ]
        }

    @staticmethod
    def personal_leverage_health_check(
        total_assets: float,
        total_debt: float,
        monthly_income: float,
        monthly_debt_payments: float,
        asset_volatility_estimate: float
    ) -> Dict[str, Any]:
        """
        Translates leverage crisis lessons into personal financial health metrics.

        Most people do not think they use leverage, but mortgages, car loans,
        and margin accounts are all forms of leverage.
        """
        debt_to_asset_ratio = total_debt / total_assets if total_assets > 0 else float('inf')
        leverage_ratio = total_assets / (total_assets - total_debt) if total_assets > total_debt else float('inf')
        debt_service_ratio = monthly_debt_payments / monthly_income
        equity = total_assets - total_debt

        drop_to_insolvency = (equity / total_assets) if total_assets > 0 else 0
        estimated_annual_risk = asset_volatility_estimate * total_assets

        if leverage_ratio < 1.5:
            risk_level = "LOW"
            advice = "Your leverage is conservative. You can absorb most market shocks."
        elif leverage_ratio < 3.0:
            risk_level = "MODERATE"
            advice = "You carry some leverage. A 30-40% drop in assets could cause stress."
        elif leverage_ratio < 5.0:
            risk_level = "HIGH"
            advice = "High leverage. A significant market decline could put you underwater."
        else:
            risk_level = "DANGEROUS"
            advice = "Extremely high leverage. A 20% asset decline could wipe out your equity."

        return {
            "personal_balance_sheet": {
                "total_assets": total_assets,
                "total_debt": total_debt,
                "net_worth": equity
            },
            "leverage_metrics": {
                "leverage_ratio": round(leverage_ratio, 2),
                "debt_to_assets_pct": round(debt_to_asset_ratio * 100, 1),
                "debt_service_ratio_pct": round(debt_service_ratio * 100, 1),
                "asset_drop_to_insolvency_pct": round(drop_to_insolvency * 100, 1)
            },
            "risk_assessment": {
                "risk_level": risk_level,
                "advice": advice
            },
            "plain_english": (
                f"Your total leverage is {leverage_ratio:.1f}x. "
                f"Your assets only need to fall {drop_to_insolvency*100:.1f}% "
                f"to make your total debt equal your total assets (technical insolvency). "
                f"You spend {debt_service_ratio*100:.1f}% of your monthly income "
                f"on debt payments. Risk level: {risk_level}. {advice}"
            )
        }