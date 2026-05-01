"""
calc_views.py
─────────────────────────────────────────────────────────────
REST endpoints for the Credit Risk & Financing calculator suite.
All endpoints: POST with JSON → JSON response.
No authentication required (AllowAny) for demo purposes.

Covers WQU Financial Markets M1, Lessons 1, 2 & 3.

Endpoint summary:
    LESSON 1 – Saving and Borrowing
        POST /calc/simple-interest/
        POST /calc/compound-interest/
        POST /calc/future-value/
        POST /calc/present-value/
        POST /calc/implied-rate/
        POST /calc/continuous-compounding/
        POST /calc/time-to-double/
        POST /calc/compounding-conversion/
        POST /calc/forward-rate/
        POST /calc/fisher-equation/
        POST /calc/retirement/
        POST /calc/savings-vs-borrowing/

    LESSON 2 – Counterparties and Credit Risk
        POST /calc/default-loss/
        POST /calc/collateral-coverage/
        POST /calc/creditworthiness/
        POST /calc/debt-covenant/

    LESSON 3 – Buying and Selling Short
        POST /calc/bond-price/annual/
        POST /calc/bond-price/semiannual/
        POST /calc/ytm/
        POST /calc/zero-coupon-yield/
        POST /calc/credit-spread/
        POST /calc/bid-ask-spread/
        POST /calc/short-sale-pnl/
        POST /calc/short-interest-ratio/
        POST /calc/short-squeeze/
"""

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.permissions import AllowAny
from rest_framework import status

from ..credit_risk_and_financing_calcs import (
    # Lesson 1
    simple_interest,
    compound_interest,
    future_value_compound,
    present_value_compound,
    implied_rate,
    continuous_compounding,
    time_to_double_continuous,
    convert_compounding_frequency,
    forward_rate,
    fisher_equation,
    retirement_annual_contribution,
    savings_vs_borrowing,
    growth_schedule,
    # Lesson 2
    default_loss_estimator,
    collateral_coverage,
    creditworthiness_score,
    debt_covenant_check,
    # Lesson 3
    bond_price_annual,
    bond_price_semiannual,
    yield_to_maturity,
    zero_coupon_bond_yield,
    credit_spread,
    bid_ask_spread,
    short_sale_pnl,
    short_interest_ratio,
    bond_price_yield_schedule,
    short_squeeze_scenario,
)


# ─── Helpers ────────────────────────────────────────────────────────────────

def _float(data: dict, key: str, required: bool = True) -> float | None:
    val = data.get(key)
    if val is None:
        if required:
            raise KeyError(f"Missing required field: '{key}'")
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be a number. Got: {val!r}")


def _int(data: dict, key: str, required: bool = True) -> int | None:
    val = data.get(key)
    if val is None:
        if required:
            raise KeyError(f"Missing required field: '{key}'")
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be an integer. Got: {val!r}")


def _bool(data: dict, key: str, default: bool = True) -> bool:
    val = data.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).lower() in ("true", "1", "yes")


def _str(data: dict, key: str, default: str = "") -> str:
    return str(data.get(key, default))


def _err(e: Exception) -> Response:
    return Response({"detail": str(e), "error": True},
                    status=status.HTTP_400_BAD_REQUEST)


# ═══════════════════════════════════════════════════════════════════════════
# LESSON 1 VIEWS
# ═══════════════════════════════════════════════════════════════════════════

class SimpleInterestView(APIView):
    """
    POST /calc/simple-interest/
    Body: { principal, rate (%), years }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            result = simple_interest(
                principal=_float(d, "principal"),
                rate=_float(d, "rate") / 100,
                years=_float(d, "years"),
            )
            result["schedule"] = growth_schedule(
                _float(d, "principal"), _float(d, "rate") / 100,
                int(_float(d, "years")), mode="simple"
            )
            return Response(result)
        except (KeyError, ValueError) as e:
            return _err(e)


class CompoundInterestView(APIView):
    """
    POST /calc/compound-interest/
    Body: { principal, rate (%), years }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            result = compound_interest(
                principal=_float(d, "principal"),
                rate=_float(d, "rate") / 100,
                years=_float(d, "years"),
            )
            result["schedule"] = growth_schedule(
                _float(d, "principal"), _float(d, "rate") / 100,
                int(_float(d, "years")), mode="compound"
            )
            # Also include simple schedule for comparison
            result["simple_schedule"] = growth_schedule(
                _float(d, "principal"), _float(d, "rate") / 100,
                int(_float(d, "years")), mode="simple"
            )
            return Response(result)
        except (KeyError, ValueError) as e:
            return _err(e)


class FutureValueView(APIView):
    """
    POST /calc/future-value/
    Body: { present_value, rate (%), years }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(future_value_compound(
                pv=_float(d, "present_value"),
                rate=_float(d, "rate") / 100,
                years=_float(d, "years"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class PresentValueView(APIView):
    """
    POST /calc/present-value/
    Body: { future_value, rate (%), years }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(present_value_compound(
                fv=_float(d, "future_value"),
                rate=_float(d, "rate") / 100,
                years=_float(d, "years"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class ImpliedRateView(APIView):
    """
    POST /calc/implied-rate/
    Body: { present_value, future_value, years }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(implied_rate(
                pv=_float(d, "present_value"),
                fv=_float(d, "future_value"),
                years=_float(d, "years"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class ContinuousCompoundingView(APIView):
    """
    POST /calc/continuous-compounding/
    Body: { principal, rate (%), years }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            result = continuous_compounding(
                pv=_float(d, "principal"),
                rate=_float(d, "rate") / 100,
                years=_float(d, "years"),
            )
            result["schedule"] = growth_schedule(
                _float(d, "principal"), _float(d, "rate") / 100,
                int(_float(d, "years")), mode="continuous"
            )
            result["compound_schedule"] = growth_schedule(
                _float(d, "principal"), _float(d, "rate") / 100,
                int(_float(d, "years")), mode="compound"
            )
            return Response(result)
        except (KeyError, ValueError) as e:
            return _err(e)


class TimeToDoubleView(APIView):
    """
    POST /calc/time-to-double/
    Body: { rate (%) }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(time_to_double_continuous(rate=_float(d, "rate") / 100))
        except (KeyError, ValueError) as e:
            return _err(e)


class CompoundingConversionView(APIView):
    """
    POST /calc/compounding-conversion/
    Body: { rate (%), freq_from, freq_to }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(convert_compounding_frequency(
                r_m=_float(d, "rate") / 100,
                m=_int(d, "freq_from"),
                q=_int(d, "freq_to"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class ForwardRateView(APIView):
    """
    POST /calc/forward-rate/
    Body: { spot_rate_t (%), maturity_t, spot_rate_s (%), maturity_s }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(forward_rate(
                spot_t=_float(d, "spot_rate_t") / 100,
                t=_int(d, "maturity_t"),
                spot_s=_float(d, "spot_rate_s") / 100,
                s=_int(d, "maturity_s"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class FisherEquationView(APIView):
    """
    POST /calc/fisher-equation/
    Body: { nominal_rate (%), inflation_rate (%) }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(fisher_equation(
                nominal_rate=_float(d, "nominal_rate") / 100,
                inflation_rate=_float(d, "inflation_rate") / 100,
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class RetirementView(APIView):
    """
    POST /calc/retirement/
    Body: { target_amount, discount_rate (%), investment_return (%), years }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(retirement_annual_contribution(
                target_pv=_float(d, "target_amount"),
                discount_rate=_float(d, "discount_rate") / 100,
                investment_return=_float(d, "investment_return") / 100,
                years_to_retire=_int(d, "years"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class SavingsVsBorrowingView(APIView):
    """
    POST /calc/savings-vs-borrowing/
    Body: { amount, savings_rate (%), borrowing_rate (%), years }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(savings_vs_borrowing(
                amount=_float(d, "amount"),
                savings_rate=_float(d, "savings_rate") / 100,
                borrowing_rate=_float(d, "borrowing_rate") / 100,
                years=_float(d, "years"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


# ═══════════════════════════════════════════════════════════════════════════
# LESSON 2 VIEWS – Credit Risk
# ═══════════════════════════════════════════════════════════════════════════

class DefaultLossView(APIView):
    """
    POST /calc/default-loss/
    Body: { principal, recovery_rate (%), fdic_insured (bool), fdic_limit (optional) }

    Shows how much a depositor/creditor loses when a bank/borrower defaults,
    with and without deposit insurance.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(default_loss_estimator(
                principal=_float(d, "principal"),
                recovery_rate=_float(d, "recovery_rate") / 100,
                fdic_insured=_bool(d, "fdic_insured", default=False),
                fdic_limit=_float(d, "fdic_limit", required=False) or 250_000.0,
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class CollateralCoverageView(APIView):
    """
    POST /calc/collateral-coverage/
    Body: { loan_amount, collateral_value, collateral_type (optional: 'physical'|'financial') }

    Assesses whether collateral adequately secures a loan.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(collateral_coverage(
                loan_amount=_float(d, "loan_amount"),
                collateral_value=_float(d, "collateral_value"),
                collateral_type=_str(d, "collateral_type") or "physical",
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class CreditworthinessView(APIView):
    """
    POST /calc/creditworthiness/
    Body: {
        payment_history_score (0-100),
        debt_to_income_ratio (%),
        loan_amount,
        annual_income,
        years_employed,
        has_collateral (bool)
    }

    Returns a credit score, tier (PRIME/NEAR-PRIME/SUB-PRIME/HIGH-RISK),
    and expected interest rate premium.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(creditworthiness_score(
                payment_history_score=_int(d, "payment_history_score"),
                debt_to_income_ratio=_float(d, "debt_to_income_ratio") / 100,
                loan_amount=_float(d, "loan_amount"),
                annual_income=_float(d, "annual_income"),
                years_employed=_float(d, "years_employed"),
                has_collateral=_bool(d, "has_collateral", default=False),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class DebtCovenantView(APIView):
    """
    POST /calc/debt-covenant/
    Body: {
        current_ratio,
        debt_equity_ratio,
        interest_coverage,
        covenant_current_min (optional, default 1.5),
        covenant_de_max (optional, default 3.0),
        covenant_ic_min (optional, default 2.0)
    }

    Checks if a company is in breach of its debt covenants.
    Breach can trigger cross-default → bankruptcy.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(debt_covenant_check(
                current_ratio=_float(d, "current_ratio"),
                debt_equity_ratio=_float(d, "debt_equity_ratio"),
                interest_coverage=_float(d, "interest_coverage"),
                covenant_current_min=_float(d, "covenant_current_min", required=False) or 1.5,
                covenant_de_max=_float(d, "covenant_de_max", required=False) or 3.0,
                covenant_ic_min=_float(d, "covenant_ic_min", required=False) or 2.0,
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


# ═══════════════════════════════════════════════════════════════════════════
# LESSON 3 VIEWS – Bonds, YTM, Credit Risk, Bid-Ask, Shorting
# ═══════════════════════════════════════════════════════════════════════════

class BondPriceAnnualView(APIView):
    """
    POST /calc/bond-price/annual/
    Body: { face_value, coupon_rate (%), years, discount_rate (%) }

    Prices a bond with annual coupon payments using DCF.
    Returns price, par status, cash-flow schedule, and price-yield curve.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            result = bond_price_annual(
                face_value=_float(d, "face_value"),
                coupon_rate=_float(d, "coupon_rate") / 100,
                years=_int(d, "years"),
                discount_rate=_float(d, "discount_rate") / 100,
            )
            result["price_yield_schedule"] = bond_price_yield_schedule(
                face_value=_float(d, "face_value"),
                coupon_rate=_float(d, "coupon_rate") / 100,
                years=_int(d, "years"),
                frequency=1,
            )
            return Response(result)
        except (KeyError, ValueError) as e:
            return _err(e)


class BondPriceSemiAnnualView(APIView):
    """
    POST /calc/bond-price/semiannual/
    Body: { face_value, coupon_rate (%), years, discount_rate (%) }

    Prices a bond with semi-annual coupon payments (U.S. standard).
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            result = bond_price_semiannual(
                face_value=_float(d, "face_value"),
                coupon_rate=_float(d, "coupon_rate") / 100,
                years=_int(d, "years"),
                discount_rate=_float(d, "discount_rate") / 100,
            )
            result["price_yield_schedule"] = bond_price_yield_schedule(
                face_value=_float(d, "face_value"),
                coupon_rate=_float(d, "coupon_rate") / 100,
                years=_int(d, "years"),
                frequency=2,
            )
            return Response(result)
        except (KeyError, ValueError) as e:
            return _err(e)


class YieldToMaturityView(APIView):
    """
    POST /calc/ytm/
    Body: { market_price, face_value, coupon_rate (%), years, frequency (1 or 2) }

    Solves for the implied YTM using bisection.
    YTM = all-in annualised return if held to maturity.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(yield_to_maturity(
                market_price=_float(d, "market_price"),
                face_value=_float(d, "face_value"),
                coupon_rate=_float(d, "coupon_rate") / 100,
                years=_int(d, "years"),
                frequency=_int(d, "frequency", required=False) or 1,
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class ZeroCouponYieldView(APIView):
    """
    POST /calc/zero-coupon-yield/
    Body: { face_value, market_price, years }

    Computes the spot rate r(0,n) from a zero-coupon bond.
    Foundation for the zero-coupon yield curve.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(zero_coupon_bond_yield(
                face_value=_float(d, "face_value"),
                market_price=_float(d, "market_price"),
                years=_int(d, "years"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class CreditSpreadView(APIView):
    """
    POST /calc/credit-spread/
    Body: { risky_yield (%), risk_free_yield (%) }

    Calculates credit spread in % and basis points.
    Classifies default risk tier (Investment Grade / High Yield / Distressed).
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(credit_spread(
                risky_yield=_float(d, "risky_yield") / 100,
                risk_free_yield=_float(d, "risk_free_yield") / 100,
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class BidAskSpreadView(APIView):
    """
    POST /calc/bid-ask-spread/
    Body: { ask_price, bid_price }

    Computes spread in price units and % of mid.
    Explains market-making economics.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(bid_ask_spread(
                ask_price=_float(d, "ask_price"),
                bid_price=_float(d, "bid_price"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class ShortSalePnLView(APIView):
    """
    POST /calc/short-sale-pnl/
    Body: {
        shares, borrow_price, short_price, cover_price,
        borrow_rate (%), holding_years, use_compound (bool, default true)
    }

    Full short sale P&L including financing cost.
    Replicates the MNQ example from Lesson 3 §7.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(short_sale_pnl(
                shares=_int(d, "shares"),
                borrow_price=_float(d, "borrow_price"),
                short_price=_float(d, "short_price"),
                cover_price=_float(d, "cover_price"),
                borrow_rate=_float(d, "borrow_rate") / 100,
                holding_years=_float(d, "holding_years"),
                use_compound=_bool(d, "use_compound", default=True),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class ShortInterestRatioView(APIView):
    """
    POST /calc/short-interest-ratio/
    Body: { shares_shorted, public_float }

    Computes SIR and short squeeze risk.
    Explains how SIR can exceed 100% via lending chains.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(short_interest_ratio(
                shares_shorted=_float(d, "shares_shorted"),
                public_float=_float(d, "public_float"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)


class ShortSqueezeView(APIView):
    """
    POST /calc/short-squeeze/
    Body: {
        shares_outstanding, shares_lendable, n_lending_chains,
        initial_price, squeeze_price_multiple,
        avg_short_entry_price, borrow_rate (%), days_held
    }

    Models a short squeeze scenario showing loss amplification
    and how lending chains create SIR > 100%.
    Based on the GameStop / GME example in Lesson 3 §9.
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            d = request.data
            return Response(short_squeeze_scenario(
                shares_outstanding=_float(d, "shares_outstanding"),
                shares_lendable=_float(d, "shares_lendable"),
                n_lending_chains=_int(d, "n_lending_chains"),
                initial_price=_float(d, "initial_price"),
                squeeze_price_multiple=_float(d, "squeeze_price_multiple"),
                avg_short_entry_price=_float(d, "avg_short_entry_price"),
                borrow_rate=_float(d, "borrow_rate") / 100,
                days_held=_float(d, "days_held"),
            ))
        except (KeyError, ValueError) as e:
            return _err(e)