"""
calc_views.py  -  Financial Data M1 REST API Views
================================================================================
All endpoints for the financial_data module.
Each view accepts JSON POST, runs the analysis, and returns results with
plain-language insights the end user can understand and act on.

Covers all 4 lessons:
  Lesson 1: Data quality, types, identifiers, 5Vs, KYD
  Lesson 2: Yield curve classification, slope dynamics, volatility
  Lesson 3: Nelson-Siegel fitting, cubic spline, Runge demo, bond pricing
  Lesson 4: Covariance, correlation, PCA, Value at Risk
"""

import json
import numpy as np
from django.http import JsonResponse
from django.views import View
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_exempt

from ..financial_data_calcs import (
    DataQualityChecker,
    YieldCurveAnalyser,
    NelsonSiegelModel,
    CubicSplineFitter,
    CovarianceCorrelationAnalyser,
    PrincipalComponentAnalysis,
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
# LESSON 1: DATA QUALITY & BEST PRACTICES VIEWS
# ============================================================================

class DataQualityAssessmentView(BaseCalcView):
    """
    POST /calc/data-quality/

    Score a data source on the 4 core quality dimensions:
    Accuracy, Completeness, Consistency, and Timeliness.

    This is the framework banks use when deciding whether to trust
    a vendor's data for credit decisions, trading, or compliance.

    Body:
    {
        "source_name": "Bloomberg Terminal",
        "accuracy_score": 9.0,
        "completeness_score": 8.5,
        "consistency_score": 9.0,
        "timeliness_score": 9.5,
        "has_predefined_fields": true,
        "is_observable": true,
        "is_cleaned_by_vendor": true
    }
    """

    def calculate(self, data: dict) -> dict:
        return DataQualityChecker.assess_data_quality(
            source_name=str(data["source_name"]),
            accuracy_score=float(data["accuracy_score"]),
            completeness_score=float(data["completeness_score"]),
            consistency_score=float(data["consistency_score"]),
            timeliness_score=float(data["timeliness_score"]),
            has_predefined_fields=bool(data.get("has_predefined_fields", True)),
            is_observable=bool(data.get("is_observable", True)),
            is_cleaned_by_vendor=bool(data.get("is_cleaned_by_vendor", True))
        )


class DataTypeClassificationView(BaseCalcView):
    """
    POST /calc/data-type/

    Classify a dataset as structured, semi-structured, or unstructured.
    Returns recommended storage technology and Python tools.

    Body:
    {
        "data_description": "daily closing stock prices in a table"
    }
    """

    def calculate(self, data: dict) -> dict:
        return DataQualityChecker.classify_data_type(
            data_description=str(data["data_description"])
        )


class SecurityIdentifierView(BaseCalcView):
    """
    POST /calc/security-identifier/

    Explain what a security identifier means and what it tells you.
    Covers: ticker, CUSIP, SEDOL, ISIN.

    Body:
    {
        "identifier_type": "isin",
        "value": "US0378331005"
    }
    """

    def calculate(self, data: dict) -> dict:
        return DataQualityChecker.identify_security(
            identifier_type=str(data["identifier_type"]),
            value=str(data["value"])
        )


class TimezoneAlignmentView(BaseCalcView):
    """
    POST /calc/timezone-alignment/

    Solve the timezone alignment problem when combining data
    from exchanges in different parts of the world.

    Body:
    {
        "exchanges": [
            {"name": "Sydney Stock Exchange", "city": "Sydney", "close_gmt": 6},
            {"name": "Nigerian Stock Exchange", "city": "Lagos", "close_gmt": 14},
            {"name": "New York Stock Exchange", "city": "New York", "close_gmt": 21}
        ]
    }
    """

    def calculate(self, data: dict) -> dict:
        exchanges = data["exchanges"]
        return DataQualityChecker.timezone_alignment_analysis(exchanges)


class SurvivorshipBiasView(BaseCalcView):
    """
    POST /calc/survivorship-bias/

    Check whether a study is affected by survivorship bias.
    This is one of the most common mistakes in financial research -
    only studying the companies that survived makes results look too good.

    Body:
    {
        "study_start_year": 2007,
        "study_end_year": 2022,
        "universe_method": "current_only",
        "num_bankruptcies_excluded": 15
    }
    """

    def calculate(self, data: dict) -> dict:
        return DataQualityChecker.survivorship_bias_check(
            study_start_year=int(data["study_start_year"]),
            study_end_year=int(data["study_end_year"]),
            universe_method=str(data.get("universe_method", "current_only")),
            num_bankruptcies_excluded=int(data.get("num_bankruptcies_excluded", 0))
        )


@method_decorator(csrf_exempt, name='dispatch')
class FiveVsAnalysisView(View):
    """
    GET /calc/five-vs/

    Return the 5 Vs of Big Data framework with financial examples.
    No inputs needed. Shows how each V applies to financial datasets.

    This view is GET-only. It takes no body and returns the same structured
    reference data every time. It does not extend BaseCalcView because it has
    no POST body to parse - the response is a static reference payload.
    """

    def get(self, request, *args, **kwargs):
        result = {
            "five_vs": DataQualityChecker.FIVE_VS_DEFINITIONS,
            "financial_examples": {
                "Volume": (
                    "NYSE generates over 1 billion trade messages per day. "
                    "A single second of tick data for 500 stocks can be millions of rows."
                ),
                "Variety": (
                    "Bond prices (structured), earnings call transcripts (unstructured), "
                    "Bloomberg news JSON feeds (semi-structured). All three must be combined."
                ),
                "Velocity": (
                    "High-frequency traders process data in microseconds. "
                    "GDP data comes quarterly. Same analytical framework, completely different speeds."
                ),
                "Veracity": (
                    "Spoofed orders (placed then cancelled to manipulate prices) corrupt trade data. "
                    "Corporate earnings can be restated. Credit ratings can be wrong (see 2008)."
                ),
                "Value": (
                    "Satellite images of parking lots outside Walmart stores can predict earnings "
                    "before they are announced. The data is only valuable if it leads to better decisions."
                )
            },
            "plain_english": (
                "The 5 Vs are a checklist for evaluating any financial dataset. "
                "Volume and Velocity tell you about scale and speed. "
                "Variety tells you what form the data takes. "
                "Veracity asks: can I trust this? "
                "Value asks: does any of this actually help me make money or manage risk?"
            )
        }
        return JsonResponse({"status": "success", "data": result})


# ============================================================================
# LESSON 2: YIELD CURVE ANALYSIS VIEWS
# ============================================================================

class YieldCurveClassificationView(BaseCalcView):
    """
    POST /calc/yield-curve-classify/

    Classify a yield curve as normal, flat, or inverted.
    Gives level, slope (10Y-2Y spread), and curvature analysis.

    Body:
    {
        "yields_pct": {
            "1M": 5.30, "3M": 5.40, "6M": 5.45, "1Y": 5.20,
            "2Y": 4.80, "3Y": 4.60, "5Y": 4.30, "7Y": 4.25,
            "10Y": 4.20, "20Y": 4.40, "30Y": 4.35
        }
    }
    """

    def calculate(self, data: dict) -> dict:
        yields_pct = {k: float(v) for k, v in data["yields_pct"].items()}
        return YieldCurveAnalyser.classify_yield_curve(yields_pct)


class YieldCurveSlopeDynamicsView(BaseCalcView):
    """
    POST /calc/yield-curve-slope-dynamics/

    Analyse whether the yield curve steepened or flattened between two dates.
    Classifies the move as: Bull/Bear Steepening, Bull/Bear Flattening,
    or a Parallel Level Shift.

    Body:
    {
        "curve_before": {"2Y": 3.00, "5Y": 3.20, "10Y": 3.50, "30Y": 3.80},
        "curve_after":  {"2Y": 4.50, "5Y": 4.60, "10Y": 4.70, "30Y": 4.90},
        "period_label": "2004-2006 Bear Flattening"
    }
    """

    def calculate(self, data: dict) -> dict:
        curve_before = {k: float(v) for k, v in data["curve_before"].items()}
        curve_after = {k: float(v) for k, v in data["curve_after"].items()}
        return YieldCurveAnalyser.slope_dynamics_analysis(
            curve_before=curve_before,
            curve_after=curve_after,
            period_label=str(data.get("period_label", "observed period"))
        )


class YieldVolatilityView(BaseCalcView):
    """
    POST /calc/yield-volatility/

    Calculate yield volatility across maturities.
    Shows which part of the yield curve moves the most.
    Short-term yields are typically more volatile than long-term yields
    because the Fed directly controls short rates.

    Body:
    {
        "yields_history": [
            {"1M": 1.52, "2Y": 1.56, "10Y": 1.83, "30Y": 2.28},
            {"1M": 1.60, "2Y": 1.58, "10Y": 1.85, "30Y": 2.30}
        ]
    }
    """

    def calculate(self, data: dict) -> dict:
        history = data["yields_history"]
        return YieldCurveAnalyser.volatility_by_maturity(history)


# ============================================================================
# LESSON 3: YIELD CURVE FITTING VIEWS
# ============================================================================

class NelsonSiegelFitView(BaseCalcView):
    """
    POST /calc/nelson-siegel-fit/

    Fit the Nelson-Siegel model to observed yield data.
    Returns the 3 factor parameters (Level, Slope, Curvature),
    a smooth fitted curve, and the model fit quality.

    Body:
    {
        "maturities_years": [0.083, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30],
        "yields_pct": [5.30, 5.40, 5.45, 5.20, 4.80, 4.60, 4.30, 4.25, 4.20, 4.40, 4.35]
    }
    """

    def calculate(self, data: dict) -> dict:
        maturities = [float(m) for m in data["maturities_years"]]
        yields = [float(y) if y is not None else float('nan')
                  for y in data["yields_pct"]]
        return NelsonSiegelModel.fit(maturities, yields)


class NelsonSiegelPredictView(BaseCalcView):
    """
    POST /calc/nelson-siegel-predict/

    Given a fitted Nelson-Siegel model, estimate the yield
    for any target maturity not in the published data.

    Body:
    {
        "beta0": 4.20,
        "beta1": -1.10,
        "beta2": 0.50,
        "tau": 2.5,
        "target_maturity_years": 8.5
    }
    """

    def calculate(self, data: dict) -> dict:
        return NelsonSiegelModel.predict_yield(
            beta0=float(data["beta0"]),
            beta1=float(data["beta1"]),
            beta2=float(data["beta2"]),
            tau=float(data["tau"]),
            target_maturity_years=float(data["target_maturity_years"])
        )


class CubicSplineFitView(BaseCalcView):
    """
    POST /calc/cubic-spline-fit/

    Fit a cubic spline through yield data points.
    Unlike Nelson-Siegel, the spline passes through every data point exactly.
    Produces a smooth curve that can be used to discount any cash flow.

    Body:
    {
        "maturities_years": [2, 5, 10, 30],
        "yields_pct": [1.56, 1.63, 1.83, 2.28],
        "predict_at": [3, 7, 8.5, 15, 25]
    }
    """

    def calculate(self, data: dict) -> dict:
        maturities = [float(m) for m in data["maturities_years"]]
        yields = [float(y) for y in data["yields_pct"]]
        predict_at = [float(p) for p in data.get("predict_at", [])]
        return CubicSplineFitter.fit_and_predict(maturities, yields, predict_at)


class RungePhenomenonView(BaseCalcView):
    """
    POST /calc/runge-phenomenon/

    Demonstrate why high-order polynomial interpolation is dangerous.
    Shows the famous Runge (1901) example where more data points
    in a single polynomial makes the fit WORSE, not better.
    Compares the polynomial failure with cubic spline success.

    Body:
    {
        "n_points": 6
    }
    """

    def calculate(self, data: dict) -> dict:
        n_points = int(data.get("n_points", 6))
        return CubicSplineFitter.runge_phenomenon_demo(n_points)


class BondPricingFromCurveView(BaseCalcView):
    """
    POST /calc/bond-price-from-curve/

    Price a bond using a fitted yield curve to discount each cash flow
    at the appropriate spot rate for that maturity.

    This is more accurate than using a single YTM because each payment
    is discounted at the correct rate for when it arrives.

    Body:
    {
        "face_value": 1000,
        "coupon_rate": 0.05,
        "coupon_frequency": 2,
        "maturity_years": 10,
        "spline_maturities": [2, 5, 10, 30],
        "spline_yields": [1.56, 1.63, 1.83, 2.28]
    }
    """

    def calculate(self, data: dict) -> dict:
        return CubicSplineFitter.price_bond_from_curve(
            face_value=float(data["face_value"]),
            coupon_rate=float(data["coupon_rate"]),
            coupon_frequency=int(data.get("coupon_frequency", 2)),
            maturity_years=float(data["maturity_years"]),
            spline_maturities=[float(m) for m in data["spline_maturities"]],
            spline_yields=[float(y) for y in data["spline_yields"]]
        )


# ============================================================================
# LESSON 4: BIVARIATE ANALYSIS, PCA, AND VAR VIEWS
# ============================================================================

class CovarianceMatrixView(BaseCalcView):
    """
    POST /calc/covariance-matrix/

    Compute the covariance matrix for multiple yield series.
    Shows how yield maturities move together in absolute terms.

    Body:
    {
        "yield_data": {
            "2Y":  [1.56, 1.58, 1.55, 1.60, 1.62],
            "5Y":  [1.63, 1.65, 1.61, 1.67, 1.70],
            "10Y": [1.83, 1.85, 1.80, 1.88, 1.90],
            "30Y": [2.28, 2.30, 2.25, 2.32, 2.35]
        }
    }
    """

    def calculate(self, data: dict) -> dict:
        yield_data = {k: [float(v) for v in vals]
                      for k, vals in data["yield_data"].items()}
        return CovarianceCorrelationAnalyser.compute_covariance_matrix(yield_data)


class CorrelationMatrixView(BaseCalcView):
    """
    POST /calc/correlation-matrix/

    Compute the correlation matrix for multiple yield series.
    Unlike covariance, correlations are always between -1 and +1
    so you can compare different pairs fairly.

    Key finding: adjacent maturities (2Y and 3Y) have correlations near 1.0.
    Far-apart maturities still positively correlate but less tightly.

    Body:
    {
        "yield_data": {
            "2Y":  [1.56, 1.58, 1.55, 1.60, 1.62],
            "5Y":  [1.63, 1.65, 1.61, 1.67, 1.70],
            "10Y": [1.83, 1.85, 1.80, 1.88, 1.90],
            "30Y": [2.28, 2.30, 2.25, 2.32, 2.35]
        }
    }
    """

    def calculate(self, data: dict) -> dict:
        yield_data = {k: [float(v) for v in vals]
                      for k, vals in data["yield_data"].items()}
        return CovarianceCorrelationAnalyser.compute_correlation_matrix(yield_data)


class StandardizeDataView(BaseCalcView):
    """
    POST /calc/standardize-data/

    Standardize yield data to mean=0 and std=1.
    This is the mandatory first step before running PCA.
    Without it, variables with larger values dominate the analysis.

    Body:
    {
        "yield_data": {
            "2Y":  [1.56, 1.58, 1.55, 1.60, 1.62],
            "5Y":  [1.63, 1.65, 1.61, 1.67, 1.70],
            "10Y": [1.83, 1.85, 1.80, 1.88, 1.90]
        }
    }
    """

    def calculate(self, data: dict) -> dict:
        yield_data = {k: [float(v) for v in vals]
                      for k, vals in data["yield_data"].items()}
        return PrincipalComponentAnalysis.standardize(yield_data)


class PCAView(BaseCalcView):
    """
    POST /calc/pca/

    Run full Principal Component Analysis on yield data.
    Extracts the key factors driving yield curve movement:
    - PC1: Level (84% of variance) - entire curve shifts
    - PC2: Slope (15% of variance) - short vs long rates
    - PC3: Curvature (1% of variance) - middle of curve

    Body:
    {
        "yield_data": {
            "1M":  [5.30, 5.28, 5.32],
            "3M":  [5.40, 5.38, 5.42],
            "30Y": [4.35, 4.33, 4.37]
        },
        "n_components": 3
    }
    """

    def calculate(self, data: dict) -> dict:
        yield_data = {k: [float(v) for v in vals]
                      for k, vals in data["yield_data"].items()}
        n_components = int(data.get("n_components", 3))
        return PrincipalComponentAnalysis.compute_pca(yield_data, n_components)


class ValueAtRiskView(BaseCalcView):
    """
    POST /calc/var/

    Calculate 1-day Value at Risk (VaR) for a Treasury bond portfolio
    using PCA to reduce the yield curve to its key risk factors.

    VaR tells you: on a typical bad day, how much could I lose?
    At 95% confidence, you are protected on 95 out of 100 days.

    Body:
    {
        "portfolio": {
            "2": 2000000,
            "5": 2000000,
            "10": 1000000
        },
        "yield_changes": {
            "2Y":  [0.001, -0.002, 0.003, -0.001],
            "5Y":  [0.0008, -0.0015, 0.002, -0.0008],
            "10Y": [0.0005, -0.001, 0.0015, -0.0006]
        },
        "confidence_level": 0.95,
        "n_components": 2
    }
    """

    def calculate(self, data: dict) -> dict:
        portfolio = {int(k): float(v) for k, v in data["portfolio"].items()}
        yield_changes = {k: [float(v) for v in vals]
                         for k, vals in data["yield_changes"].items()}
        return PrincipalComponentAnalysis.value_at_risk_pca(
            portfolio=portfolio,
            yield_changes=yield_changes,
            confidence_level=float(data.get("confidence_level", 0.95)),
            n_components=int(data.get("n_components", 2))
        )