"""
equities_and_cryptocurrencies_views.py
================================================================================
REST API Views for WQU Financial Data M2 - Equities and Cryptocurrencies.

Each view accepts JSON POST, validates user input, runs the calculation,
and returns results with deep plain-language insights.

Lesson 1 views: Simple/log returns, annualized returns, future value, investment comparison
Lesson 2 views: Variance, correlation, Sharpe, Semivariance, normality, t-distribution
Lesson 3 views: Matrix symmetry, positive definite check, Cholesky, Monte Carlo
"""

import json
import numpy as np
from django.http import JsonResponse
from django.views import View
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_exempt

from ..equities_and_cryptocurrencies_calcs import (
    InvestmentReturnEngine,
    ReturnRiskAnalyser,
    SpecialMatrixAnalyser,
)


# ============================================================================
# BASE VIEW
# ============================================================================

@method_decorator(csrf_exempt, name='dispatch')
class BaseCalcView(View):
    """Shared base: JSON parsing, error formatting, consistent response envelope."""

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
        raise NotImplementedError


# ============================================================================
# LESSON 1: FINANCIAL ASSET DATA VIEWS
# ============================================================================

class SimpleReturnView(BaseCalcView):
    """
    POST /calc/simple-return/

    Calculate the simple return on a single investment.
    You provide the price you paid, the price today, and how much you invested.
    The API tells you exactly what happened to your money.

    This uses the formula: (final - initial) / initial
    It also tells you the number of shares you could have bought and
    the final dollar value of your holding.

    Body:
    {
        "initial_price": 94.13,
        "final_price": 185.22,
        "investment_amount": 1000
    }
    """

    def calculate(self, data: dict) -> dict:
        return InvestmentReturnEngine.compute_simple_return(
            initial_price=float(data["initial_price"]),
            final_price=float(data["final_price"]),
            investment_amount=float(data.get("investment_amount", 1000.0))
        )


class LogReturnView(BaseCalcView):
    """
    POST /calc/log-return/

    Calculate the log (natural logarithm) return between two prices.
    Log returns are the standard in professional finance because they
    compound correctly over time and are closer to normally distributed.

    For daily moves under 5%, log and simple returns give nearly identical
    answers. For volatile assets like Bitcoin or during a crash, the
    difference matters significantly.

    Body:
    {
        "initial_price": 100.0,
        "final_price": 80.0
    }
    """

    def calculate(self, data: dict) -> dict:
        return InvestmentReturnEngine.compute_log_return(
            initial_price=float(data["initial_price"]),
            final_price=float(data["final_price"])
        )


class AnnualizedReturnView(BaseCalcView):
    """
    POST /calc/annualized-return/

    Convert a series of daily log returns into a proper annualized return.
    The correct method is the geometric mean, NOT the arithmetic mean.
    The arithmetic mean overstates performance when there are losing periods.

    Also returns annualized volatility so you can see both sides: return AND risk.

    Body:
    {
        "daily_log_returns": [0.0012, -0.0034, 0.0056, -0.0021, 0.0078, ...],
        "asset_type": "stock"
    }

    asset_type: "stock" (252 trading days) or "crypto" (365 days)
    """

    def calculate(self, data: dict) -> dict:
        returns = [float(r) for r in data["daily_log_returns"]]
        asset_type = str(data.get("asset_type", "stock")).lower()
        if asset_type not in ("stock", "crypto"):
            raise ValueError("asset_type must be 'stock' or 'crypto'")
        return InvestmentReturnEngine.annualize_returns(returns, asset_type)


class FutureValueProjectionView(BaseCalcView):
    """
    POST /calc/future-value/

    Project how much an investment could be worth in N years,
    assuming the historical average daily return continues.

    Uses continuous compounding (the mathematically correct method
    for log returns). Returns the projected value, total return,
    and an honest warning about the limits of projection.

    Body:
    {
        "initial_investment": 10000,
        "avg_daily_log_return": 0.000471,
        "projection_years": 10,
        "asset_type": "stock"
    }
    """

    def calculate(self, data: dict) -> dict:
        return InvestmentReturnEngine.future_value_projection(
            initial_investment=float(data["initial_investment"]),
            avg_daily_log_return=float(data["avg_daily_log_return"]),
            projection_years=int(data["projection_years"]),
            asset_type=str(data.get("asset_type", "stock"))
        )


class InvestmentComparisonView(BaseCalcView):
    """
    POST /calc/investment-comparison/

    Compare multiple investments side by side across four metrics:
    high-low range, moving average volatility, standard deviation, and daily return.
    Also computes Sharpe ratio and Semivariance for each.

    This replicates the investCompare() function from the lesson with deeper analysis.
    User provides their actual return series for each asset.

    Body:
    {
        "assets": {
            "SP500": {
                "daily_log_returns": [0.0012, -0.0034, ...],
                "prices": [4500, 4510, 4488, ...],
                "asset_type": "stock"
            },
            "Bitcoin": {
                "daily_log_returns": [0.032, -0.045, ...],
                "prices": [42000, 43200, 41100, ...],
                "asset_type": "crypto"
            }
        }
    }
    """

    def calculate(self, data: dict) -> dict:
        raw_assets = data["assets"]
        formatted = {}
        for name, asset_data in raw_assets.items():
            formatted[str(name)] = {
                "daily_log_returns": [float(r) for r in asset_data.get("daily_log_returns", [])],
                "prices": [float(p) for p in asset_data.get("prices", [])],
                "asset_type": str(asset_data.get("asset_type", "stock"))
            }
        return InvestmentReturnEngine.compare_investments(formatted)


# ============================================================================
# LESSON 2: RETURN & RISK ANALYSIS VIEWS
# ============================================================================

class VarianceAndStdView(BaseCalcView):
    """
    POST /calc/variance-std/

    Calculate variance and standard deviation of daily returns.
    Standard deviation is the foundational volatility metric in finance.
    It answers: on a typical day, how far from average does this asset move?

    The response also annualizes the volatility so you can compare it
    to the commonly cited figures like 'the S&P 500 has 15% annual volatility'.

    Body:
    {
        "returns": [0.0012, -0.0034, 0.0056, ...],
        "asset_name": "Apple"
    }
    """

    def calculate(self, data: dict) -> dict:
        returns = [float(r) for r in data["returns"]]
        asset_name = str(data.get("asset_name", "Asset"))
        return ReturnRiskAnalyser.compute_variance_and_std(returns, asset_name)


class CorrelationCovarianceView(BaseCalcView):
    """
    POST /calc/correlation-covariance/

    Compute covariance and Pearson correlation matrices for multiple assets.
    Identifies the strongest and weakest relationships between assets.

    Correlation is between -1 and +1.
    +1 = move perfectly together.
    -1 = move in perfect opposite directions.
    0 = completely unrelated.

    For portfolio building: lower correlation between assets = better diversification.

    Body:
    {
        "returns": {
            "SP500":  [0.0012, -0.0034, 0.0056, ...],
            "NASDAQ": [0.0014, -0.0038, 0.0062, ...],
            "Bitcoin": [0.032, -0.045, 0.018, ...]
        }
    }
    """

    def calculate(self, data: dict) -> dict:
        returns_dict = {k: [float(r) for r in v] for k, v in data["returns"].items()}
        return ReturnRiskAnalyser.compute_correlation_and_covariance(returns_dict)


class SharpeRatioView(BaseCalcView):
    """
    POST /calc/sharpe-ratio/

    Calculate the Sharpe Ratio: return earned per unit of risk taken.

    Formula: (average return - risk-free rate) / standard deviation

    A higher Sharpe Ratio means you are being better compensated for the
    volatility you are accepting. It is the most common single-number
    summary of investment quality used by professional fund managers.

    Body:
    {
        "returns": [0.0012, -0.0034, 0.0056, ...],
        "risk_free_daily": 0.000018,
        "asset_name": "S&P 500"
    }

    risk_free_daily: daily equivalent of the risk-free rate.
    If the annual risk-free rate is 4.5%, the daily is 0.045 / 252 = 0.0001786.
    """

    def calculate(self, data: dict) -> dict:
        returns = [float(r) for r in data["returns"]]
        risk_free = float(data.get("risk_free_daily", 0.0))
        asset_name = str(data.get("asset_name", "Asset"))
        return ReturnRiskAnalyser.compute_sharpe_ratio(returns, risk_free, asset_name)


class SemivarianceView(BaseCalcView):
    """
    POST /calc/semivariance/

    Calculate Semivariance (downside risk only) and the Sortino Ratio.

    Unlike standard deviation which penalizes ALL volatility, semivariance
    only counts the BAD days: days when returns fell below the average.
    This makes it a more investor-friendly risk metric.

    The Sortino Ratio is the Sharpe Ratio but using semi-deviation in the denominator.
    It is a more honest measure of risk-adjusted performance.

    Body:
    {
        "returns": [0.0012, -0.0034, 0.0056, ...],
        "risk_free_daily": 0.0,
        "asset_name": "Bitcoin"
    }
    """

    def calculate(self, data: dict) -> dict:
        returns = [float(r) for r in data["returns"]]
        risk_free = float(data.get("risk_free_daily", 0.0))
        asset_name = str(data.get("asset_name", "Asset"))
        return ReturnRiskAnalyser.compute_semivariance_and_sortino(returns, risk_free, asset_name)


class NormalityTestView(BaseCalcView):
    """
    POST /calc/normality-test/

    Test whether your daily returns follow a normal distribution.
    This is critically important because almost every standard risk model
    (VaR, Black-Scholes, MPT) assumes normality. If returns are not normal,
    those models are underestimating your real risk.

    Runs both the D'Agostino-Pearson test and the Jarque-Bera test.
    Measures skewness (are crashes more common than rallies?),
    kurtosis (are extreme events more frequent than predicted?),
    and counts actual outliers vs expected outliers under normality.

    Body:
    {
        "returns": [0.0012, -0.0034, 0.0056, ...],
        "asset_name": "S&P 500"
    }
    """

    def calculate(self, data: dict) -> dict:
        returns = [float(r) for r in data["returns"]]
        asset_name = str(data.get("asset_name", "Asset"))
        return ReturnRiskAnalyser.test_normality(returns, asset_name)


class StudentTFitView(BaseCalcView):
    """
    POST /calc/student-t-fit/

    Fit a Student's t-distribution to daily returns using Maximum Likelihood Estimation.

    Since stock returns have fat tails (extreme events happen more than normal
    distributions predict), the t-distribution is a more realistic model.
    The 'degrees of freedom' parameter tells you how fat the tails are.

    A low df (3-5) means crashes are very common relative to a normal model.
    This is why standard VaR models failed so badly during the 2008 crisis.

    Body:
    {
        "returns": [0.0012, -0.0034, 0.0056, ...],
        "asset_name": "S&P 500"
    }
    """

    def calculate(self, data: dict) -> dict:
        returns = [float(r) for r in data["returns"]]
        asset_name = str(data.get("asset_name", "Asset"))
        return ReturnRiskAnalyser.fit_student_t_distribution(returns, asset_name)


# ============================================================================
# LESSON 3: SPECIAL MATRICES VIEWS
# ============================================================================

class SymmetricMatrixCheckView(BaseCalcView):
    """
    POST /calc/symmetric-check/

    Verify whether a matrix is symmetric (equal to its own transpose).
    Also returns eigenvalues and rank.

    Covariance and correlation matrices in finance are ALWAYS symmetric
    because Cov(A, B) = Cov(B, A). If a matrix you are using as a
    covariance matrix is not symmetric, something went wrong in construction.

    Body:
    {
        "matrix": [
            [0.000149, 0.000160, 0.000023],
            [0.000160, 0.000183, 0.000026],
            [0.000023, 0.000026, 0.000841]
        ],
        "name": "SP500-NASDAQ-Bitcoin Covariance"
    }
    """

    def calculate(self, data: dict) -> dict:
        matrix = [[float(x) for x in row] for row in data["matrix"]]
        name = str(data.get("name", "Matrix"))
        return SpecialMatrixAnalyser.verify_symmetric(matrix, name)


class PositiveDefiniteCheckView(BaseCalcView):
    """
    POST /calc/positive-definite-check/

    Check whether a matrix is positive definite or positive semidefinite.

    A valid covariance or correlation matrix MUST be positive semidefinite.
    This guarantees that every possible portfolio has non-negative variance.
    If eigenvalues go negative, the matrix cannot be used safely in
    portfolio optimization or Cholesky factorization.

    Body:
    {
        "matrix": [
            [1.0,   0.943, 0.205],
            [0.943, 1.0,   0.207],
            [0.205, 0.207, 1.0  ]
        ],
        "name": "Return Correlation Matrix"
    }
    """

    def calculate(self, data: dict) -> dict:
        matrix = [[float(x) for x in row] for row in data["matrix"]]
        name = str(data.get("name", "Matrix"))
        return SpecialMatrixAnalyser.check_positive_definite(matrix, name)


class CholeskyFactorizationView(BaseCalcView):
    """
    POST /calc/cholesky/

    Perform Cholesky factorization of a positive definite matrix: S = L * L^T.

    The Cholesky factor L is the key ingredient for Monte Carlo simulation.
    It is the mathematical 'square root' of a covariance or correlation matrix.
    Once you have L, you can generate correlated random returns that respect
    the real-world relationships between your assets.

    Body:
    {
        "matrix": [
            [1.0,   0.943],
            [0.943, 1.0  ]
        ],
        "name": "SP500-NASDAQ Correlation"
    }
    """

    def calculate(self, data: dict) -> dict:
        matrix = [[float(x) for x in row] for row in data["matrix"]]
        name = str(data.get("name", "Matrix"))
        return SpecialMatrixAnalyser.cholesky_factorization(matrix, name)


class MonteCarloSimulationView(BaseCalcView):
    """
    POST /calc/monte-carlo/

    Generate thousands of simulated trading days for multiple assets,
    preserving their real-world correlations using Cholesky factorization.

    This is exactly how banks and hedge funds generate risk scenarios.
    The simulated returns respect the correlation structure of the real assets:
    when one stock falls in the simulation, correlated stocks also tend to fall.

    Body:
    {
        "correlation_matrix": [
            [1.0,   0.943, 0.205],
            [0.943, 1.0,   0.207],
            [0.205, 0.207, 1.0  ]
        ],
        "asset_names": ["SP500", "NASDAQ", "Bitcoin"],
        "n_simulations": 1000,
        "daily_means": [0.000471, 0.000539, 0.00198],
        "daily_stds": [0.01221, 0.01352, 0.04582]
    }
    """

    def calculate(self, data: dict) -> dict:
        corr_matrix = [[float(x) for x in row] for row in data["correlation_matrix"]]
        asset_names = [str(n) for n in data["asset_names"]]
        n_sims = int(data.get("n_simulations", 1000))

        daily_means = None
        if "daily_means" in data:
            daily_means = [float(m) for m in data["daily_means"]]

        daily_stds = None
        if "daily_stds" in data:
            daily_stds = [float(s) for s in data["daily_stds"]]

        if n_sims > 100000:
            raise ValueError("n_simulations capped at 100,000 to avoid timeout.")

        return SpecialMatrixAnalyser.monte_carlo_correlated_returns(
            correlation_matrix=corr_matrix,
            asset_names=asset_names,
            n_simulations=n_sims,
            daily_means=daily_means,
            daily_stds=daily_stds
        )


class CovarianceToCorrelationView(BaseCalcView):
    """
    POST /calc/cov-to-corr/

    Convert a covariance matrix to a correlation matrix, or validate
    that you have done it correctly. Also extracts the standard deviations
    of each asset from the diagonal of the covariance matrix.

    This conversion is important because covariance values are hard to
    interpret (they are in 'percent squared'), while correlation values
    are always between -1 and +1 regardless of scale.

    Body:
    {
        "covariance_matrix": [
            [0.000149, 0.000160, 0.000023],
            [0.000160, 0.000183, 0.000026],
            [0.000023, 0.000026, 0.000841]
        ],
        "asset_names": ["SP500", "NASDAQ", "Bitcoin"]
    }
    """

    def calculate(self, data: dict) -> dict:
        cov_matrix = [[float(x) for x in row] for row in data["covariance_matrix"]]
        asset_names = [str(n) for n in data["asset_names"]]
        return SpecialMatrixAnalyser.covariance_to_correlation_conversion(cov_matrix, asset_names)