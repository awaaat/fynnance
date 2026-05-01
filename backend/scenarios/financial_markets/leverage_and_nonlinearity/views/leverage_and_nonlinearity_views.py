"""
calc_views.py  -  Leverage & Non-linearity API Views
================================================================================
All routes under scenarios/financial_markets/leverage_and_nonlinearity/

Every view:
  - Accepts POST with JSON body
  - Returns JSON with calculated results + plain-language insights
  - Validates inputs and returns clear error messages
  - Follows the exact pattern of credit_risk_and_financing/views/calc_views.py
"""

import json
from django.http import JsonResponse
from django.views import View
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_exempt

from ..leverage_calcs import (
    LeverageCalculator,
    MarginAccountSimulator,
    BlackScholesPricer,
    OptionGreeks,
    OptionStrategyAnalyser,
    ConvexityAnalysis,
    LeverageCrisisAnalyser,
    LeveragedPosition,
    OptionContract,
)


# ============================================================================
# BASE VIEW
# ============================================================================

@method_decorator(csrf_exempt, name='dispatch')
class BaseCalcView(View):
    """
    Shared base: parses JSON body, wraps errors uniformly.
    All child views implement `calculate(data) -> dict`.
    """

    def post(self, request, *args, **kwargs):
        try:
            data = json.loads(request.body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JsonResponse({"error": "Invalid JSON body."}, status=400)

        try:
            result = self.calculate(data)
            return JsonResponse(result, safe=False)
        except (ValueError, KeyError, TypeError) as exc:
            return JsonResponse({"error": str(exc)}, status=400)
        except Exception as exc:
            return JsonResponse({"error": f"Calculation error: {str(exc)}"}, status=500)

    def calculate(self, data: dict) -> dict:
        raise NotImplementedError


# ============================================================================
# LESSON 1 VIEWS: LEVERAGE
# ============================================================================

class LeverageRatioView(BaseCalcView):
    """
    POST /calc/leverage-ratio/

    Calculates how leveraged a position is.

    Body:
        total_position  : float  - total size of the trade (your cash + borrowed)
        equity          : float  - your own money in the trade

    Returns the leverage ratio and plain-language explanation.

    Example: total_position=50000, equity=10000 -> 5x leverage
    """

    def calculate(self, data):
        total_position = float(data["total_position"])
        equity = float(data["equity"])
        ratio = LeverageCalculator.leverage_ratio(total_position, equity)
        borrowed = total_position - equity
        return {
            "leverage_ratio": round(ratio, 4),
            "total_position": total_position,
            "equity": equity,
            "borrowed": borrowed,
            "plain_english": (
                f"You are controlling ${total_position:,.2f} of assets with "
                f"${equity:,.2f} of your own money. You borrowed ${borrowed:,.2f}. "
                f"That is {ratio:.1f}x leverage: every 1% the market moves, "
                f"your money moves {ratio:.1f}%."
            )
        }


class LeveragedReturnView(BaseCalcView):
    """
    POST /calc/leveraged-return/

    Shows what a leveraged position returns for a given asset move.

    Body:
        asset_return          : float  - how much the asset moved (0.10 = 10%)
        leverage_ratio        : float  - how much leverage was used (5 = 5x)
        interest_rate         : float  - annual borrowing cost (0.05 = 5%)
        holding_period_years  : float  - how long the position was held (optional, default 1)

    Returns gross return, interest cost, and net return on your capital.
    """

    def calculate(self, data):
        asset_return = float(data["asset_return"])
        leverage_ratio = float(data["leverage_ratio"])
        interest_rate = float(data["interest_rate"])
        holding_period = float(data.get("holding_period_years", 1.0))
        return LeverageCalculator.leveraged_return(
            asset_return, leverage_ratio, interest_rate, holding_period
        )


class MarginCallPriceView(BaseCalcView):
    """
    POST /calc/margin-call-price/

    Calculates the exact stock price that triggers a margin call.

    Body:
        equity_invested      : float  - your own cash in the trade
        total_position       : float  - full trade size including borrowed funds
        asset_price          : float  - current price of the asset
        interest_rate        : float  - annual borrowing rate (optional, default 0.05)
        maintenance_margin   : float  - minimum margin ratio broker requires
                                        (optional, default 0.25 = 25%)

    Returns the margin call trigger price and how far the asset can fall
    before you get the dreaded call.
    """

    def calculate(self, data):
        position = LeveragedPosition(
            equity_invested=float(data["equity_invested"]),
            total_position=float(data["total_position"]),
            asset_price=float(data["asset_price"]),
            interest_rate=float(data.get("interest_rate", 0.05)),
        )
        maintenance_margin = float(data.get("maintenance_margin", 0.25))
        return LeverageCalculator.margin_call_price(position, maintenance_margin)


class LiquidationScenariosView(BaseCalcView):
    """
    POST /calc/liquidation-scenarios/

    Shows what happens to your money at multiple price outcomes.
    Reveals how leverage turns small market moves into large personal losses.

    Body:
        equity_invested  : float        - your own cash
        total_position   : float        - full trade size
        asset_price      : float        - current asset price
        interest_rate    : float        - borrowing rate (optional, default 0.05)
        price_changes    : list[float]  - list of % moves to test
                                          e.g. [-0.5, -0.3, -0.1, 0.1, 0.3]

    Returns a scenario table with what you gain or lose at each price.
    """

    def calculate(self, data):
        position = LeveragedPosition(
            equity_invested=float(data["equity_invested"]),
            total_position=float(data["total_position"]),
            asset_price=float(data["asset_price"]),
            interest_rate=float(data.get("interest_rate", 0.05)),
        )
        price_changes = [float(x) for x in data["price_changes"]]
        return LeverageCalculator.liquidation_scenarios(position, price_changes)


class CostOfCarryView(BaseCalcView):
    """
    POST /calc/cost-of-carry/

    Shows how daily interest charges erode returns the longer you hold.

    Body:
        equity_invested      : float        - your own cash
        total_position       : float        - full trade size
        asset_price          : float        - current asset price
        interest_rate        : float        - annual borrowing rate
        expected_return      : float        - expected annual return on the asset
        holding_periods      : list[float]  - list of time periods in years to analyse
                                              e.g. [0.25, 0.5, 1.0, 2.0]

    Returns how much interest you pay and the minimum return needed to break even
    at each holding period.
    """

    def calculate(self, data):
        position = LeveragedPosition(
            equity_invested=float(data["equity_invested"]),
            total_position=float(data["total_position"]),
            asset_price=float(data["asset_price"]),
            interest_rate=float(data["interest_rate"]),
        )
        expected_return = float(data["expected_return"])
        holding_periods = [float(x) for x in data["holding_periods"]]
        return LeverageCalculator.cost_of_carry_analysis(
            position, expected_return, holding_periods
        )


class MarginAccountSimulationView(BaseCalcView):
    """
    POST /calc/margin-account-simulation/

    Day-by-day simulation of a leveraged margin account.
    Shows equity, margin ratio, and any forced liquidation events per day.

    Body:
        initial_equity       : float        - starting cash in the account
        leverage             : float        - leverage multiplier (e.g. 3 = 3x)
        daily_returns        : list[float]  - sequence of daily returns
                                              e.g. [0.01, -0.02, 0.005, -0.03]
        interest_rate        : float        - annual borrowing rate (optional, default 0.05)
        maintenance_margin   : float        - minimum margin ratio (optional, default 0.25)

    Returns day-by-day account status including margin calls and liquidations.
    """

    def calculate(self, data):
        initial_equity = float(data["initial_equity"])
        leverage = float(data["leverage"])
        daily_returns = [float(x) for x in data["daily_returns"]]
        interest_rate = float(data.get("interest_rate", 0.05))
        maintenance_margin = float(data.get("maintenance_margin", 0.25))
        return MarginAccountSimulator.simulate_daily_pnl(
            initial_equity, leverage, daily_returns, interest_rate, maintenance_margin
        )


# ============================================================================
# LESSON 2 VIEWS: OPTIONS
# ============================================================================

def _build_option(data: dict) -> OptionContract:
    """Helper: build an OptionContract from raw request data."""
    return OptionContract(
        underlying_price=float(data["underlying_price"]),
        strike_price=float(data["strike_price"]),
        time_to_expiry=float(data["time_to_expiry"]),
        volatility=float(data["volatility"]),
        risk_free_rate=float(data["risk_free_rate"]),
        option_type=str(data["option_type"]).lower(),
        contracts=int(data.get("contracts", 1)),
    )


class OptionPricerView(BaseCalcView):
    """
    POST /calc/option-pricer/

    Prices a European call or put option using the Black-Scholes model.
    Returns price, intrinsic value, time value, and moneyness status.

    Body:
        underlying_price  : float  - current stock price
        strike_price      : float  - option exercise price
        time_to_expiry    : float  - years to expiry (0.5 = 6 months)
        volatility        : float  - annualised volatility (0.20 = 20%)
        risk_free_rate    : float  - risk-free interest rate (0.04 = 4%)
        option_type       : str    - 'call' or 'put'
        contracts         : int    - number of contracts (optional, default 1)

    Returns the full option price breakdown with real-world explanation.
    """

    def calculate(self, data):
        option = _build_option(data)
        return BlackScholesPricer.price(option)


class OptionPayoffTableView(BaseCalcView):
    """
    POST /calc/option-payoff/

    Shows exact profit/loss at different stock prices at expiry.
    Identifies the breakeven price and maximum loss.

    Body:
        underlying_price  : float        - current stock price
        strike_price      : float        - option exercise price
        time_to_expiry    : float        - years to expiry
        volatility        : float        - annualised volatility
        risk_free_rate    : float        - risk-free rate
        option_type       : str          - 'call' or 'put'
        contracts         : int          - number of contracts (optional)
        final_prices      : list[float]  - stock prices to evaluate at expiry
                                           e.g. [80, 90, 100, 110, 120, 130]

    Returns payoff table and breakeven stock price.
    """

    def calculate(self, data):
        option = _build_option(data)
        final_prices = [float(x) for x in data["final_prices"]]
        return BlackScholesPricer.payoff_at_expiry(option, final_prices)


class OptionGreeksView(BaseCalcView):
    """
    POST /calc/option-greeks/

    Calculates all five Greeks for an option and explains each one
    in plain English: what it means, what it costs, what it means for your risk.

    Body:
        underlying_price  : float  - current stock price
        strike_price      : float  - strike price
        time_to_expiry    : float  - years to expiry
        volatility        : float  - annualised volatility
        risk_free_rate    : float  - risk-free rate
        option_type       : str    - 'call' or 'put'

    Returns Delta, Gamma, Theta, Vega, Rho with plain-language interpretation.
    """

    def calculate(self, data):
        option = _build_option(data)
        return OptionGreeks.calculate_all(option)


class DeltaProfileView(BaseCalcView):
    """
    POST /calc/delta-profile/

    Shows how Delta changes as the stock price moves across a range.
    Visualises the non-linear, S-curve nature of option risk.

    Body:
        underlying_price   : float        - current stock price
        strike_price       : float        - strike price
        time_to_expiry     : float        - years to expiry
        volatility         : float        - annualised volatility
        risk_free_rate     : float        - risk-free rate
        option_type        : str          - 'call' or 'put'
        stock_price_range  : list[float]  - prices to plot Delta at
                                            e.g. [60, 70, 80, 90, 100, 110, 120, 130, 140]

    Returns Delta at each price point for charting the non-linear exposure curve.
    """

    def calculate(self, data):
        option = _build_option(data)
        stock_price_range = [float(x) for x in data["stock_price_range"]]
        return OptionGreeks.delta_profile(option, stock_price_range)


class CoveredCallView(BaseCalcView):
    """
    POST /calc/covered-call/

    Analyses a covered call strategy: owning shares and selling call options
    against them to generate income while capping upside.

    Body:
        shares_owned        : int    - number of shares you own
        purchase_price      : float  - price you originally paid per share
        current_price       : float  - today's stock price
        underlying_price    : float  - same as current_price for the option
        strike_price        : float  - strike of the call you are selling
        time_to_expiry      : float  - years to expiry
        volatility          : float  - annualised volatility
        risk_free_rate      : float  - risk-free rate
        contracts           : int    - number of call contracts to sell

    Returns: income earned, maximum profit, breakeven, and what-if analysis.
    """

    def calculate(self, data):
        shares_owned = int(data["shares_owned"])
        purchase_price = float(data["purchase_price"])
        current_price = float(data["current_price"])
        call_option = _build_option({**data, "option_type": "call"})
        return OptionStrategyAnalyser.covered_call(
            shares_owned, purchase_price, current_price, call_option
        )


class ProtectivePutView(BaseCalcView):
    """
    POST /calc/protective-put/

    Analyses a protective put: owning shares AND buying put options as insurance.
    Shows the cost of protection vs the floor it creates below your portfolio.

    Body:
        shares_owned      : int    - number of shares you own
        purchase_price    : float  - price you originally paid per share
        current_price     : float  - today's stock price
        underlying_price  : float  - same as current_price for the option
        strike_price      : float  - put strike (your protection floor)
        time_to_expiry    : float  - years to expiry
        volatility        : float  - annualised volatility
        risk_free_rate    : float  - risk-free rate
        contracts         : int    - number of put contracts to buy

    Returns: insurance cost, maximum loss with and without the put, breakeven.
    """

    def calculate(self, data):
        shares_owned = int(data["shares_owned"])
        purchase_price = float(data["purchase_price"])
        current_price = float(data["current_price"])
        put_option = _build_option({**data, "option_type": "put"})
        return OptionStrategyAnalyser.protective_put(
            shares_owned, purchase_price, current_price, put_option
        )


class StraddleAnalysisView(BaseCalcView):
    """
    POST /calc/straddle/

    Analyses a long straddle: buying both a call and put at the same strike.
    You profit from BIG moves in either direction. Lose if the stock barely moves.

    Body:
        underlying_price  : float  - current stock price
        strike_price      : float  - strike for both the call and put
        time_to_expiry    : float  - years to expiry
        volatility        : float  - annualised volatility
        risk_free_rate    : float  - risk-free rate
        contracts         : int    - number of straddles (optional, default 1)

    Returns: total cost, upper/lower breakevens, and when to use this strategy.
    """

    def calculate(self, data):
        call_option = _build_option({**data, "option_type": "call"})
        put_option = _build_option({**data, "option_type": "put"})
        return OptionStrategyAnalyser.straddle_analysis(call_option, put_option)


# ============================================================================
# LESSON 3 VIEWS: NON-LINEARITY & CONVEXITY
# ============================================================================

class OptionNonlinearityView(BaseCalcView):
    """
    POST /calc/option-nonlinearity/

    Compares option returns vs stock returns for the same market moves.
    Demonstrates that options do NOT move in a straight line with the stock.

    Body:
        underlying_price  : float        - current stock price
        strike_price      : float        - strike price
        time_to_expiry    : float        - years to expiry
        volatility        : float        - annualised volatility
        risk_free_rate    : float        - risk-free rate
        option_type       : str          - 'call' or 'put'
        stock_moves       : list[float]  - percentage moves to test
                                           e.g. [-0.20, -0.10, -0.05, 0.05, 0.10, 0.20]

    Returns side-by-side stock return vs option return at each scenario.
    Reveals the curvature (non-linearity) that makes options so powerful and risky.
    """

    def calculate(self, data):
        option = _build_option(data)
        stock_moves = [float(x) for x in data["stock_moves"]]
        return ConvexityAnalysis.option_nonlinearity_demo(option, stock_moves)


class BondConvexityView(BaseCalcView):
    """
    POST /calc/bond-convexity/

    Calculates bond Duration and Convexity, then shows how they affect
    bond prices when interest rates change.

    Duration = the linear price sensitivity to rate changes.
    Convexity = the curved correction that always helps the bondholder.

    Body:
        face_value        : float        - bond par value (e.g. 1000)
        coupon_rate       : float        - annual coupon rate (0.05 = 5%)
        yield_to_maturity : float        - current yield (0.06 = 6%)
        maturity_years    : int          - years to maturity
        yield_changes     : list[float]  - rate changes to test
                                           e.g. [-0.02, -0.01, 0.01, 0.02]

    Returns Duration, Convexity, and price change scenarios with explanations.
    """

    def calculate(self, data):
        face_value = float(data["face_value"])
        coupon_rate = float(data["coupon_rate"])
        ytm = float(data["yield_to_maturity"])
        maturity_years = int(data["maturity_years"])
        yield_changes = [float(x) for x in data["yield_changes"]]
        return ConvexityAnalysis.bond_convexity(
            face_value, coupon_rate, ytm, maturity_years, yield_changes
        )


class GammaPnLView(BaseCalcView):
    """
    POST /calc/gamma-pnl/

    Breaks down daily option P&L into three components:
      - Delta P&L: what you make from the stock moving directionally
      - Gamma P&L: the non-linear bonus from convexity (always positive)
      - Theta cost: value lost each day just from time passing

    Shows the daily tug-of-war between time decay and gamma gains.

    Body:
        underlying_price  : float        - current stock price
        strike_price      : float        - strike price
        time_to_expiry    : float        - years to expiry
        volatility        : float        - annualised volatility
        risk_free_rate    : float        - risk-free rate
        option_type       : str          - 'call' or 'put'
        daily_moves       : list[float]  - daily % moves to analyse
                                           e.g. [-0.03, -0.01, 0.0, 0.01, 0.03]

    Returns per-component P&L breakdown and which days gamma beats theta.
    """

    def calculate(self, data):
        option = _build_option(data)
        daily_moves = [float(x) for x in data["daily_moves"]]
        return ConvexityAnalysis.gamma_pnl_analysis(option, daily_moves)


# ============================================================================
# LESSON 4 VIEWS: REAL-WORLD CRISES
# ============================================================================

class LTCMCollapseView(BaseCalcView):
    """
    POST /calc/ltcm-collapse/

    Replicates the mechanics of the LTCM 1998 collapse.
    Shows how high leverage + correlation spike = catastrophic loss.

    LTCM bet that credit spreads would converge. Russia's 1998 default
    caused ALL their trades to lose simultaneously. Their model assumed
    correlations of 0.10. Actual crisis correlations were 0.95.

    Body:
        initial_equity          : float  - starting equity (e.g. 4.7e9 for $4.7B)
        leverage                : float  - leverage ratio used (e.g. 25)
        initial_spread          : float  - credit spread at entry (e.g. 0.005 = 50bps)
        stressed_spread         : float  - spread during crisis (e.g. 0.030 = 300bps)
        correlation_assumption  : float  - model correlation (optional, default 0.10)
        actual_correlation      : float  - crisis correlation (optional, default 0.95)
        position_size           : float  - size of one trade (optional, default 1e9)

    Returns the full collapse mechanics and lessons.
    """

    def calculate(self, data):
        return LeverageCrisisAnalyser.ltcm_style_collapse(
            initial_equity=float(data["initial_equity"]),
            leverage=float(data["leverage"]),
            initial_spread=float(data["initial_spread"]),
            stressed_spread=float(data["stressed_spread"]),
            correlation_assumption=float(data.get("correlation_assumption", 0.10)),
            actual_correlation=float(data.get("actual_correlation", 0.95)),
            position_size=float(data.get("position_size", 1e9)),
        )


class ShortSqueezeView(BaseCalcView):
    """
    POST /calc/short-squeeze/

    Models short squeeze mechanics: what happens when heavily-shorted
    stocks rise and force short sellers to buy to stop losses.

    Replicates the GameStop January 2021 scenario structure.

    Body:
        stock_ticker        : str         - ticker name for the scenario label
        shares_shorted      : int         - how many shares you shorted
        short_entry_price   : float       - price at which you entered the short
        squeeze_prices      : list[float] - stock prices during the squeeze
                                            e.g. [20, 50, 100, 200, 483]
        float_shares_total  : int         - total shares available to trade
        short_interest_pct  : float       - % of float that is shorted
        days_to_cover       : float       - average days needed to cover all shorts

    Returns loss at each squeeze price and squeeze risk assessment.
    """

    def calculate(self, data):
        return LeverageCrisisAnalyser.short_squeeze_mechanics(
            stock_ticker=str(data["stock_ticker"]),
            shares_shorted=int(data["shares_shorted"]),
            short_entry_price=float(data["short_entry_price"]),
            squeeze_prices=[float(x) for x in data["squeeze_prices"]],
            float_shares_total=int(data["float_shares_total"]),
            short_interest_pct=float(data["short_interest_pct"]),
            days_to_cover=float(data["days_to_cover"]),
        )


class CrisisTimelineView(BaseCalcView):
    """
    POST /calc/crisis-timeline/

    Returns a chronological map of leverage-driven financial crises.
    Shows the repeating eight-step pattern from calm to collapse.

    No body parameters required. Returns the full crisis database with:
      - LTCM 1998
      - Quant Blow-Up 2007
      - Global Financial Crisis 2008
      - GameStop 2021
      - Crypto Cascade 2022

    Also returns universal survival rules derived from all crises.
    """

    def calculate(self, data):
        return LeverageCrisisAnalyser.leverage_crisis_timeline()


class PersonalLeverageHealthCheckView(BaseCalcView):
    """
    POST /calc/personal-leverage-health/

    Translates institutional leverage lessons into personal finance.
    Mortgages, car loans, and investment loans are all leverage.

    Body:
        total_assets               : float  - everything you own (home, investments, cash)
        total_debt                 : float  - everything you owe (mortgage, loans, credit cards)
        monthly_income             : float  - monthly take-home income
        monthly_debt_payments      : float  - total monthly debt servicing
        asset_volatility_estimate  : float  - rough annual volatility of your assets
                                             (0.10 for conservative, 0.20 for equity-heavy)

    Returns: leverage ratio, debt service ratio, risk level, and plain-English advice.
    """

    def calculate(self, data):
        return LeverageCrisisAnalyser.personal_leverage_health_check(
            total_assets=float(data["total_assets"]),
            total_debt=float(data["total_debt"]),
            monthly_income=float(data["monthly_income"]),
            monthly_debt_payments=float(data["monthly_debt_payments"]),
            asset_volatility_estimate=float(data["asset_volatility_estimate"]),
        )