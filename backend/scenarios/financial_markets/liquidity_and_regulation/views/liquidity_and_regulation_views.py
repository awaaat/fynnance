"""
calc_views.py  -  Leverage & Non-linearity REST API Views
================================================================================
All endpoints for the leverage_and_nonlinearity module.
Each view accepts JSON POST, runs the calculation, and returns results with
plain-language insights the end investor can actually understand and act on.

Structure mirrors credit_risk_and_financing and returns_and_volatility modules.
"""

import numpy as np
from django.http import JsonResponse
from django.views import View
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_exempt
import json
import traceback

from ..leverage_calcs import (
    LeveragedPosition,
    OptionContract,
    LeverageCalculator,
    MarginAccountSimulator,
    BlackScholesPricer,
    OptionGreeks,
    OptionStrategyAnalyser,
    ConvexityAnalysis,
    LeverageCrisisAnalyser,
)


# ============================================================================
# BASE VIEW
# ============================================================================

@method_decorator(csrf_exempt, name='dispatch')
class BaseCalcView(View):
    """
    Shared base for all calculation views.
    Handles JSON parsing, error formatting, and consistent response structure.
    """

    def parse_body(self, request) -> dict:
        try:
            return json.loads(request.body)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in request body: {e}")

    def success(self, data: dict, status: int = 200) -> JsonResponse:
        return JsonResponse({"status": "success", "data": data}, status=status)

    def error(self, message: str, status: int = 400) -> JsonResponse:
        return JsonResponse({"status": "error", "message": message}, status=status)

    def post(self, request, *args, **kwargs):
        try:
            body = self.parse_body(request)
            result = self.calculate(body)
            return self.success(result)
        except (ValueError, KeyError) as e:
            return self.error(str(e), 400)
        except Exception as e:
            return self.error(f"Calculation error: {str(e)}", 500)

    def calculate(self, data: dict) -> dict:
        raise NotImplementedError("Subclasses must implement calculate()")


# ============================================================================
# LESSON 1: LEVERAGE VIEWS
# ============================================================================

class LeverageRatioView(BaseCalcView):
    """
    POST /calc/leverage-ratio/

    Calculate the leverage ratio for a position.

    Body:
    {
        "total_position": 50000,
        "equity_invested": 10000
    }
    """

    def calculate(self, data: dict) -> dict:
        total_position = float(data["total_position"])
        equity = float(data["equity_invested"])

        ratio = LeverageCalculator.leverage_ratio(total_position, equity)
        borrowed = total_position - equity

        return {
            "leverage_ratio": round(ratio, 2),
            "equity_invested": equity,
            "total_position": total_position,
            "borrowed_amount": borrowed,
            "plain_english": (
                f"You control ${total_position:,.2f} worth of assets "
                f"using only ${equity:,.2f} of your own money. "
                f"You borrowed ${borrowed:,.2f}. "
                f"That is {ratio:.1f}x leverage. "
                f"Every 1% the asset moves, your money moves {ratio:.1f}%."
            )
        }


class LeveragedReturnView(BaseCalcView):
    """
    POST /calc/leveraged-return/

    Calculate net return on a leveraged position after borrowing costs.

    Body:
    {
        "asset_return": 0.10,
        "leverage_ratio": 5.0,
        "interest_rate": 0.05,
        "holding_period_years": 1.0
    }
    """

    def calculate(self, data: dict) -> dict:
        return LeverageCalculator.leveraged_return(
            asset_return=float(data["asset_return"]),
            leverage_ratio=float(data["leverage_ratio"]),
            interest_rate=float(data.get("interest_rate", 0.05)),
            holding_period_years=float(data.get("holding_period_years", 1.0))
        )


class MarginCallPriceView(BaseCalcView):
    """
    POST /calc/margin-call-price/

    Calculate the price at which a broker will force you to add cash
    or close the position.

    Body:
    {
        "equity_invested": 10000,
        "total_position": 50000,
        "asset_price": 100.00,
        "interest_rate": 0.05,
        "maintenance_margin": 0.25
    }
    """

    def calculate(self, data: dict) -> dict:
        position = LeveragedPosition(
            equity_invested=float(data["equity_invested"]),
            total_position=float(data["total_position"]),
            asset_price=float(data["asset_price"]),
            interest_rate=float(data.get("interest_rate", 0.05))
        )
        return LeverageCalculator.margin_call_price(
            position=position,
            maintenance_margin=float(data.get("maintenance_margin", 0.25))
        )


class LiquidationScenariosView(BaseCalcView):
    """
    POST /calc/liquidation-scenarios/

    Show what happens to your equity across multiple price outcomes.

    Body:
    {
        "equity_invested": 10000,
        "total_position": 50000,
        "asset_price": 100.00,
        "interest_rate": 0.05,
        "price_changes": [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3]
    }
    """

    def calculate(self, data: dict) -> dict:
        position = LeveragedPosition(
            equity_invested=float(data["equity_invested"]),
            total_position=float(data["total_position"]),
            asset_price=float(data["asset_price"]),
            interest_rate=float(data.get("interest_rate", 0.05))
        )
        price_changes = [float(p) for p in data.get(
            "price_changes", [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3]
        )]
        return LeverageCalculator.liquidation_scenarios(position, price_changes)


class CostOfCarryView(BaseCalcView):
    """
    POST /calc/cost-of-carry/

    Show how interest payments accumulate over different holding periods.

    Body:
    {
        "equity_invested": 10000,
        "total_position": 50000,
        "asset_price": 100.00,
        "interest_rate": 0.06,
        "expected_return": 0.08,
        "holding_periods": [0.25, 0.5, 1.0, 2.0, 5.0]
    }
    """

    def calculate(self, data: dict) -> dict:
        position = LeveragedPosition(
            equity_invested=float(data["equity_invested"]),
            total_position=float(data["total_position"]),
            asset_price=float(data["asset_price"]),
            interest_rate=float(data.get("interest_rate", 0.05))
        )
        holding_periods = [float(h) for h in data.get(
            "holding_periods", [0.25, 0.5, 1.0, 2.0]
        )]
        return LeverageCalculator.cost_of_carry_analysis(
            position=position,
            expected_return=float(data.get("expected_return", 0.08)),
            holding_periods=holding_periods
        )


class MarginAccountSimulationView(BaseCalcView):
    """
    POST /calc/margin-account-simulation/

    Simulate a leveraged margin account day by day.

    Body:
    {
        "initial_equity": 10000,
        "leverage": 3.0,
        "daily_returns": [0.01, -0.02, 0.005, -0.03, 0.015],
        "interest_rate": 0.05,
        "maintenance_margin": 0.25
    }
    """

    def calculate(self, data: dict) -> dict:
        daily_returns = [float(r) for r in data["daily_returns"]]
        return MarginAccountSimulator.simulate_daily_pnl(
            initial_equity=float(data["initial_equity"]),
            leverage=float(data["leverage"]),
            daily_returns=daily_returns,
            interest_rate=float(data.get("interest_rate", 0.05)),
            maintenance_margin=float(data.get("maintenance_margin", 0.25))
        )


# ============================================================================
# LESSON 2: OPTIONS VIEWS
# ============================================================================

class OptionPriceView(BaseCalcView):
    """
    POST /calc/option-price/

    Price an option using the Black-Scholes model.

    Body:
    {
        "underlying_price": 150.00,
        "strike_price": 155.00,
        "time_to_expiry": 0.25,
        "volatility": 0.25,
        "risk_free_rate": 0.04,
        "option_type": "call",
        "contracts": 1
    }
    """

    def calculate(self, data: dict) -> dict:
        option = OptionContract(
            underlying_price=float(data["underlying_price"]),
            strike_price=float(data["strike_price"]),
            time_to_expiry=float(data["time_to_expiry"]),
            volatility=float(data["volatility"]),
            risk_free_rate=float(data.get("risk_free_rate", 0.04)),
            option_type=str(data["option_type"]).lower(),
            contracts=int(data.get("contracts", 1))
        )
        return BlackScholesPricer.price(option)


class OptionPayoffView(BaseCalcView):
    """
    POST /calc/option-payoff/

    Show profit/loss at expiry across a range of stock prices.

    Body:
    {
        "underlying_price": 150.00,
        "strike_price": 155.00,
        "time_to_expiry": 0.25,
        "volatility": 0.25,
        "risk_free_rate": 0.04,
        "option_type": "call",
        "contracts": 1,
        "final_prices": [120, 130, 140, 150, 155, 160, 165, 170, 180]
    }
    """

    def calculate(self, data: dict) -> dict:
        option = OptionContract(
            underlying_price=float(data["underlying_price"]),
            strike_price=float(data["strike_price"]),
            time_to_expiry=float(data["time_to_expiry"]),
            volatility=float(data["volatility"]),
            risk_free_rate=float(data.get("risk_free_rate", 0.04)),
            option_type=str(data["option_type"]).lower(),
            contracts=int(data.get("contracts", 1))
        )
        final_prices = [float(p) for p in data.get(
            "final_prices",
            [p * option.underlying_price for p in [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]]
        )]
        return BlackScholesPricer.payoff_at_expiry(option, final_prices)


class OptionGreeksView(BaseCalcView):
    """
    POST /calc/option-greeks/

    Calculate all five Greeks (Delta, Gamma, Theta, Vega, Rho) for an option.

    Body:
    {
        "underlying_price": 150.00,
        "strike_price": 150.00,
        "time_to_expiry": 0.25,
        "volatility": 0.25,
        "risk_free_rate": 0.04,
        "option_type": "call"
    }
    """

    def calculate(self, data: dict) -> dict:
        option = OptionContract(
            underlying_price=float(data["underlying_price"]),
            strike_price=float(data["strike_price"]),
            time_to_expiry=float(data["time_to_expiry"]),
            volatility=float(data["volatility"]),
            risk_free_rate=float(data.get("risk_free_rate", 0.04)),
            option_type=str(data["option_type"]).lower(),
            contracts=int(data.get("contracts", 1))
        )
        return OptionGreeks.calculate_all(option)


class DeltaProfileView(BaseCalcView):
    """
    POST /calc/delta-profile/

    Show how Delta changes as the stock price moves. Reveals the non-linear
    nature of options - Delta is never constant, unlike owning shares.

    Body:
    {
        "underlying_price": 150.00,
        "strike_price": 150.00,
        "time_to_expiry": 0.25,
        "volatility": 0.25,
        "risk_free_rate": 0.04,
        "option_type": "call",
        "price_range_min": 100,
        "price_range_max": 200,
        "steps": 20
    }
    """

    def calculate(self, data: dict) -> dict:
        option = OptionContract(
            underlying_price=float(data["underlying_price"]),
            strike_price=float(data["strike_price"]),
            time_to_expiry=float(data["time_to_expiry"]),
            volatility=float(data["volatility"]),
            risk_free_rate=float(data.get("risk_free_rate", 0.04)),
            option_type=str(data["option_type"]).lower(),
            contracts=int(data.get("contracts", 1))
        )
        steps = int(data.get("steps", 20))
        price_min = float(data.get("price_range_min", option.underlying_price * 0.6))
        price_max = float(data.get("price_range_max", option.underlying_price * 1.4))
        price_range = list(np.linspace(price_min, price_max, steps))
        return OptionGreeks.delta_profile(option, price_range)


class CoveredCallView(BaseCalcView):
    """
    POST /calc/covered-call/

    Analyse a covered call strategy: own shares + sell call option for income.

    Body:
    {
        "shares_owned": 100,
        "purchase_price": 140.00,
        "current_price": 150.00,
        "strike_price": 160.00,
        "time_to_expiry": 0.25,
        "volatility": 0.25,
        "risk_free_rate": 0.04,
        "contracts": 1
    }
    """

    def calculate(self, data: dict) -> dict:
        call_option = OptionContract(
            underlying_price=float(data["current_price"]),
            strike_price=float(data["strike_price"]),
            time_to_expiry=float(data["time_to_expiry"]),
            volatility=float(data["volatility"]),
            risk_free_rate=float(data.get("risk_free_rate", 0.04)),
            option_type="call",
            contracts=int(data.get("contracts", 1))
        )
        return OptionStrategyAnalyser.covered_call(
            shares_owned=int(data["shares_owned"]),
            purchase_price=float(data["purchase_price"]),
            current_price=float(data["current_price"]),
            call_option=call_option
        )


class ProtectivePutView(BaseCalcView):
    """
    POST /calc/protective-put/

    Analyse a protective put: own shares + buy put option as insurance.

    Body:
    {
        "shares_owned": 100,
        "purchase_price": 140.00,
        "current_price": 150.00,
        "strike_price": 140.00,
        "time_to_expiry": 0.25,
        "volatility": 0.25,
        "risk_free_rate": 0.04,
        "contracts": 1
    }
    """

    def calculate(self, data: dict) -> dict:
        put_option = OptionContract(
            underlying_price=float(data["current_price"]),
            strike_price=float(data["strike_price"]),
            time_to_expiry=float(data["time_to_expiry"]),
            volatility=float(data["volatility"]),
            risk_free_rate=float(data.get("risk_free_rate", 0.04)),
            option_type="put",
            contracts=int(data.get("contracts", 1))
        )
        return OptionStrategyAnalyser.protective_put(
            shares_owned=int(data["shares_owned"]),
            purchase_price=float(data["purchase_price"]),
            current_price=float(data["current_price"]),
            put_option=put_option
        )


class StraddleView(BaseCalcView):
    """
    POST /calc/straddle/

    Analyse a long straddle: buy call AND put at the same strike.
    Profits from a big move in either direction. Classic pre-earnings play.

    Body:
    {
        "underlying_price": 150.00,
        "strike_price": 150.00,
        "time_to_expiry": 0.08,
        "volatility": 0.35,
        "risk_free_rate": 0.04,
        "contracts": 1
    }
    """

    def calculate(self, data: dict) -> dict:
        shared = dict(
            underlying_price=float(data["underlying_price"]),
            strike_price=float(data["strike_price"]),
            time_to_expiry=float(data["time_to_expiry"]),
            volatility=float(data["volatility"]),
            risk_free_rate=float(data.get("risk_free_rate", 0.04)),
            contracts=int(data.get("contracts", 1))
        )
        call_option = OptionContract(**shared, option_type="call")
        put_option = OptionContract(**shared, option_type="put")
        return OptionStrategyAnalyser.straddle_analysis(call_option, put_option)


# ============================================================================
# LESSON 3: NON-LINEARITY & CONVEXITY VIEWS
# ============================================================================

class OptionNonlinearityView(BaseCalcView):
    """
    POST /calc/option-nonlinearity/

    Compare stock returns vs option returns for the same market moves.
    Demonstrates the curved, non-linear payoff structure of options.

    Body:
    {
        "underlying_price": 150.00,
        "strike_price": 150.00,
        "time_to_expiry": 0.25,
        "volatility": 0.25,
        "risk_free_rate": 0.04,
        "option_type": "call",
        "stock_moves": [-0.20, -0.10, -0.05, 0, 0.05, 0.10, 0.20]
    }
    """

    def calculate(self, data: dict) -> dict:
        option = OptionContract(
            underlying_price=float(data["underlying_price"]),
            strike_price=float(data["strike_price"]),
            time_to_expiry=float(data["time_to_expiry"]),
            volatility=float(data["volatility"]),
            risk_free_rate=float(data.get("risk_free_rate", 0.04)),
            option_type=str(data["option_type"]).lower(),
            contracts=int(data.get("contracts", 1))
        )
        stock_moves = [float(m) for m in data.get(
            "stock_moves", [-0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2]
        )]
        return ConvexityAnalysis.option_nonlinearity_demo(option, stock_moves)


class BondConvexityView(BaseCalcView):
    """
    POST /calc/bond-convexity/

    Calculate bond duration and convexity. Show how the bond price responds
    to interest rate changes with and without the convexity correction.

    Body:
    {
        "face_value": 1000,
        "coupon_rate": 0.05,
        "yield_to_maturity": 0.04,
        "maturity_years": 10,
        "yield_changes": [-0.02, -0.01, -0.005, 0.005, 0.01, 0.02]
    }
    """

    def calculate(self, data: dict) -> dict:
        yield_changes = [float(y) for y in data.get(
            "yield_changes", [-0.02, -0.01, 0.01, 0.02]
        )]
        return ConvexityAnalysis.bond_convexity(
            face_value=float(data.get("face_value", 1000)),
            coupon_rate=float(data["coupon_rate"]),
            yield_to_maturity=float(data["yield_to_maturity"]),
            maturity_years=int(data["maturity_years"]),
            yield_changes=yield_changes
        )


class GammaPnLView(BaseCalcView):
    """
    POST /calc/gamma-pnl/

    Break down daily P&L into Delta, Gamma, and Theta components.
    Shows how convexity creates real money for option buyers and real
    losses for option sellers in volatile markets.

    Body:
    {
        "underlying_price": 150.00,
        "strike_price": 150.00,
        "time_to_expiry": 0.25,
        "volatility": 0.25,
        "risk_free_rate": 0.04,
        "option_type": "call",
        "daily_moves": [-0.03, -0.01, 0, 0.01, 0.02, 0.03]
    }
    """

    def calculate(self, data: dict) -> dict:
        option = OptionContract(
            underlying_price=float(data["underlying_price"]),
            strike_price=float(data["strike_price"]),
            time_to_expiry=float(data["time_to_expiry"]),
            volatility=float(data["volatility"]),
            risk_free_rate=float(data.get("risk_free_rate", 0.04)),
            option_type=str(data["option_type"]).lower(),
            contracts=int(data.get("contracts", 1))
        )
        daily_moves = [float(m) for m in data.get(
            "daily_moves", [-0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03]
        )]
        return ConvexityAnalysis.gamma_pnl_analysis(option, daily_moves)


# ============================================================================
# LESSON 4: CRISIS & REAL-WORLD VIEWS
# ============================================================================

class LTCMCollapseView(BaseCalcView):
    """
    POST /calc/ltcm-collapse/

    Model the mechanics of the 1998 LTCM collapse.
    Shows how model correlations diverge from crisis correlations,
    and how leverage turns a manageable spread widening into total ruin.

    Body:
    {
        "initial_equity": 4700000000,
        "leverage": 25,
        "initial_spread": 0.002,
        "stressed_spread": 0.015,
        "correlation_assumption": 0.10,
        "actual_correlation": 0.95,
        "position_size": 1000000000
    }
    """

    def calculate(self, data: dict) -> dict:
        return LeverageCrisisAnalyser.ltcm_style_collapse(
            initial_equity=float(data.get("initial_equity", 4.7e9)),
            leverage=float(data.get("leverage", 25)),
            initial_spread=float(data.get("initial_spread", 0.002)),
            stressed_spread=float(data.get("stressed_spread", 0.015)),
            correlation_assumption=float(data.get("correlation_assumption", 0.10)),
            actual_correlation=float(data.get("actual_correlation", 0.95)),
            position_size=float(data.get("position_size", 1e9))
        )


class ShortSqueezeView(BaseCalcView):
    """
    POST /calc/short-squeeze/

    Model the mechanics of a short squeeze.
    Shows loss scenarios and compares conditions to historical events like GameStop.

    Body:
    {
        "stock_ticker": "GME",
        "shares_shorted": 1000,
        "short_entry_price": 20.00,
        "squeeze_prices": [30, 50, 100, 200, 400],
        "float_shares_total": 50000000,
        "short_interest_pct": 140,
        "days_to_cover": 3.5
    }
    """

    def calculate(self, data: dict) -> dict:
        squeeze_prices = [float(p) for p in data["squeeze_prices"]]
        return LeverageCrisisAnalyser.short_squeeze_mechanics(
            stock_ticker=str(data.get("stock_ticker", "STOCK")),
            shares_shorted=int(data["shares_shorted"]),
            short_entry_price=float(data["short_entry_price"]),
            squeeze_prices=squeeze_prices,
            float_shares_total=int(data.get("float_shares_total", 50_000_000)),
            short_interest_pct=float(data.get("short_interest_pct", 30)),
            days_to_cover=float(data.get("days_to_cover", 2.0))
        )


class CrisisTimelineView(BaseCalcView):
    """
    GET /calc/crisis-timeline/

    Return a chronological timeline of major leverage-driven crises.
    No inputs needed. Shows the universal pattern of leverage collapse
    and survival rules investors must know.
    """

    def get(self, request, *args, **kwargs):
        try:
            result = LeverageCrisisAnalyser.leverage_crisis_timeline()
            return self.success(result)
        except Exception as e:
            return self.error(f"Error: {str(e)}", 500)

    def calculate(self, data: dict) -> dict:
        return LeverageCrisisAnalyser.leverage_crisis_timeline()


class PersonalLeverageHealthView(BaseCalcView):
    """
    POST /calc/personal-leverage-health/

    Apply leverage crisis lessons to a user's personal financial situation.
    Mortgages, car loans, and margin accounts are all leverage. This tool
    tells users how much risk they are carrying in plain language.

    Body:
    {
        "total_assets": 500000,
        "total_debt": 300000,
        "monthly_income": 8000,
        "monthly_debt_payments": 2500,
        "asset_volatility_estimate": 0.10
    }
    """

    def calculate(self, data: dict) -> dict:
        return LeverageCrisisAnalyser.personal_leverage_health_check(
            total_assets=float(data["total_assets"]),
            total_debt=float(data["total_debt"]),
            monthly_income=float(data["monthly_income"]),
            monthly_debt_payments=float(data["monthly_debt_payments"]),
            asset_volatility_estimate=float(data.get("asset_volatility_estimate", 0.10))
        )