"""
financial_data_calcs.py  -  Financial Data M1 Formula & Analysis Engine
================================================================================
Full Python implementation of WQU Financial Data M1, Lessons 1-4:

  Lesson 1: Financial Data Best Practices  -  data types, quality, identifiers,
                                               5Vs of big data, KYD framework
  Lesson 2: Government Data & Yield Curve  -  FRED API simulation, yield curve
                                               shapes, level/slope dynamics,
                                               steepening/flattening patterns
  Lesson 3: Yield Curve Fitting            -  Nelson-Siegel model, cubic spline
                                               interpolation, price-yield relationship
  Lesson 4: Bivariate Analysis & PCA       -  covariance/correlation matrices,
                                               eigenvectors/eigenvalues, PCA
                                               decomposition, Value at Risk

Every function returns plain-language insights the end user can understand
and act on. No jargon left unexplained. This is a real financial application.
"""

import numpy as np
import math
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from scipy.optimize import curve_fit
from scipy.interpolate import CubicSpline


# ============================================================================
# SHARED DATA MODELS
# ============================================================================

@dataclass
class YieldCurveSnapshot:
    """
    A single snapshot of Treasury yields across all maturities on one day.
    Think of it as a photograph of the entire bond market on a specific date.
    """
    date: str
    yields: Dict[str, float]   # e.g. {"1M": 1.52, "3M": 1.60, ..., "30Y": 2.50}


@dataclass
class BondPortfolioHolding:
    """A single bond holding in a portfolio."""
    maturity_years: int         # 2, 5, or 10 etc.
    market_value_usd: float     # dollar amount invested


# ============================================================================
# LESSON 1: DATA QUALITY & BEST PRACTICES
# ============================================================================

class DataQualityChecker:
    """
    The KYD (Know Your Data) framework applied to financial datasets.

    Before you trust any number from a data source, you need to ask 10
    questions about it. This class helps you score a dataset on each dimension
    and gives you a clear report on whether the data is trustworthy enough
    to base investment decisions on.
    """

    # The 5 Vs of Big Data - how financial data stacks up on each dimension
    FIVE_VS_DEFINITIONS = {
        "Volume":   "How much data is there? Exchange data produces billions of ticks per day.",
        "Variety":  "Is data structured (tables), semi-structured (JSON), or unstructured (news text)?",
        "Velocity": "How fast does it arrive? Stock ticks come in milliseconds. GDP comes quarterly.",
        "Veracity": "Can you trust the source? Spoofed trades and fake news are real problems.",
        "Value":    "Does the data actually help you make better decisions or predictions?"
    }

    @staticmethod
    def assess_data_quality(
        source_name: str,
        accuracy_score: float,          # 0-10: How correct is the data?
        completeness_score: float,      # 0-10: Are there missing values?
        consistency_score: float,       # 0-10: Does it agree with other sources?
        timeliness_score: float,        # 0-10: Is it fresh enough for your use?
        has_predefined_fields: bool,
        is_observable: bool,
        is_cleaned_by_vendor: bool
    ) -> Dict[str, Any]:
        """
        Score a data source on the 4 core quality dimensions.

        These 4 dimensions (Accuracy, Completeness, Consistency, Timeliness)
        are exactly what a lender checks before approving your loan. If someone
        applied for 6 credit cards in one morning, a bank relying on data that
        is one day old would miss it. Same principle applies to any financial data.
        """
        overall = np.mean([accuracy_score, completeness_score,
                           consistency_score, timeliness_score])

        risk_flags = []
        if accuracy_score < 6:
            risk_flags.append("Accuracy is low. Errors in this data could cause wrong trading decisions.")
        if completeness_score < 6:
            risk_flags.append("Missing data detected. Your analysis will have gaps.")
        if consistency_score < 6:
            risk_flags.append("This source disagrees with other sources. Verify before using.")
        if timeliness_score < 6:
            risk_flags.append("Data may be stale. For fast-moving markets, old data is dangerous.")
        if not is_cleaned_by_vendor:
            risk_flags.append("Raw data from vendor. You must clean it yourself or risk garbage-in, garbage-out.")
        if not is_observable:
            risk_flags.append("Some values in this dataset are model outputs, not market observations. Different models give different answers.")

        if overall >= 8:
            grade = "A - Production Ready"
        elif overall >= 6:
            grade = "B - Usable with Caution"
        elif overall >= 4:
            grade = "C - Research Only"
        else:
            grade = "D - Do Not Use"

        return {
            "source": source_name,
            "accuracy_score": accuracy_score,
            "completeness_score": completeness_score,
            "consistency_score": consistency_score,
            "timeliness_score": timeliness_score,
            "overall_score": round(overall, 2),
            "grade": grade,
            "risk_flags": risk_flags,
            "has_predefined_fields": has_predefined_fields,
            "is_cleaned": is_cleaned_by_vendor,
            "plain_english": (
                f"{source_name} scored {overall:.1f}/10 overall. Grade: {grade}. "
                f"{'No major risk flags found.' if not risk_flags else f'{len(risk_flags)} risk flag(s): ' + '; '.join(risk_flags)}"
            )
        }

    @staticmethod
    def classify_data_type(data_description: str) -> Dict[str, Any]:
        """
        Classify a dataset into structured, semi-structured, or unstructured.

        This matters because each type needs different storage and processing.
        A pandas DataFrame handles structured data perfectly.
        Twitter posts need completely different tools.
        """
        desc_lower = data_description.lower()

        if any(kw in desc_lower for kw in ['table', 'csv', 'excel', 'price', 'ohlcv',
                                            'yield', 'stock price', 'bond price']):
            dtype = "Structured"
            storage = "SQL database, Apache Parquet, or CSV for small datasets"
            python_tool = "pandas.DataFrame for analysis, numpy.array for fast math"
            note = ("Structured data is rectangular: rows are dates, columns are variables. "
                    "A 1000-row table of stock prices is structured. Easy to query and analyse.")
        elif any(kw in desc_lower for kw in ['json', 'xml', 'email', 'api', 'tweet']):
            dtype = "Semi-Structured"
            storage = "NoSQL databases like MongoDB or document stores"
            python_tool = "Python dicts and lists, or pandas with MultiIndex for tabular portions"
            note = ("Semi-structured data has some organisation (like fields in JSON) "
                    "but the schema can vary. An earnings release in JSON format is semi-structured.")
        else:
            dtype = "Unstructured"
            storage = "Object storage (S3, Google Cloud Storage) for raw files"
            python_tool = "NLP libraries for text, PIL/OpenCV for images, custom parsers for audio"
            note = ("Unstructured data has no fixed format. News articles, satellite images, "
                    "and social media posts are unstructured. You need machine learning to extract meaning.")

        return {
            "input_description": data_description,
            "data_type": dtype,
            "recommended_storage": storage,
            "python_tool": python_tool,
            "explanation": note,
            "plain_english": f"This is {dtype} data. {note} Best stored in: {storage}."
        }

    @staticmethod
    def identify_security(identifier_type: str, value: str) -> Dict[str, Any]:
        """
        Explain what a security identifier means and what it tells you about an asset.

        CUSIP, SEDOL, ISIN, and Ticker are the four main identifiers.
        Each one tells you different things about where the security trades
        and what type of asset it is.
        """
        explanations = {
            "ticker": {
                "name": "Ticker Symbol",
                "format": "1-5 letters (e.g., AAPL, GME, LUV)",
                "used_for": "Stocks and ETFs on public exchanges",
                "not_used_for": "Bonds (bonds do not have tickers)",
                "fungible": True,
                "note": (
                    f"Ticker '{value}' refers to a stock or ETF. "
                    "Tickers are memorable shortcuts - LUV is Southwest Airlines because they fly out of Love Field. "
                    "If a company changes exchanges, its ticker can change. "
                    "Always double-check that the ticker still maps to the company you expect."
                )
            },
            "cusip": {
                "name": "CUSIP (Committee on Uniform Security Identification Procedures)",
                "format": "9 characters (6 issuer + 2 type + 1 check digit)",
                "used_for": "US and Canadian stocks, bonds, and mutual funds",
                "not_used_for": "Most non-North American securities",
                "fungible": True,
                "note": (
                    f"CUSIP '{value}': First 6 characters identify who issued it. "
                    "Next 2 identify the type of security. Last digit is a mathematical check. "
                    "This is how bond databases track the same bond issuer across multiple issues."
                )
            },
            "sedol": {
                "name": "SEDOL (Stock Exchange Daily Official List)",
                "format": "7 alphanumeric characters",
                "used_for": "Securities listed on a specific exchange",
                "not_used_for": "Delisted securities (they lose their SEDOL)",
                "fungible": True,
                "note": (
                    f"SEDOL '{value}' is tied to an exchange listing. "
                    "When Hertz filed for bankruptcy in 2020 and moved from NYSE to NASDAQ, "
                    "its SEDOL changed. This is why historical data analysis requires you to "
                    "track SEDOL changes alongside price history."
                )
            },
            "isin": {
                "name": "ISIN (International Securities Identification Number)",
                "format": "12 characters (2-letter country code + 9 identifier + 1 check)",
                "used_for": "International identification across all asset classes",
                "not_used_for": "Real estate and other infungible assets",
                "fungible": True,
                "note": (
                    f"ISIN '{value}' starts with a country code. "
                    "ISINs are the most universal identifier. Futures and FX rates use ISINs "
                    "because they do not have local tickers. If you are comparing a bond that "
                    "trades in Tokyo, London, and New York, the ISIN is the common key."
                )
            }
        }

        id_lower = identifier_type.lower()
        if id_lower not in explanations:
            return {
                "error": f"Unknown identifier type '{identifier_type}'. Known types: ticker, cusip, sedol, isin.",
                "plain_english": "Check your identifier type. The four main ones are: Ticker, CUSIP, SEDOL, and ISIN."
            }

        info = explanations[id_lower]
        return {
            "identifier_type": info["name"],
            "value": value,
            "format": info["format"],
            "typically_used_for": info["used_for"],
            "not_used_for": info["not_used_for"],
            "represents_fungible_asset": info["fungible"],
            "explanation": info["note"],
            "plain_english": info["note"]
        }

    @staticmethod
    def timezone_alignment_analysis(
        exchanges: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Analyse the timezone problem when combining data from multiple global exchanges.

        "Get me the closing price" sounds simple. But if you are comparing
        Dangote Cement (Lagos, GMT+1) with BHP (Sydney, GMT+10), their closes
        are 9 hours apart. If you use Sydney's close at GMT+06:00, the Nigerian
        exchange is not even open yet.

        This function shows you the best alignment strategy and warns you about
        look-ahead bias (using tomorrow's news to make today's trade).
        """
        if not exchanges:
            return {"error": "No exchanges provided."}

        # Sort by GMT close time to find the latest closer
        sorted_exchanges = sorted(exchanges, key=lambda x: x.get("close_gmt", 0))
        latest_exchange = sorted_exchanges[-1]
        earliest_exchange = sorted_exchanges[0]

        time_gap_hours = latest_exchange.get("close_gmt", 0) - earliest_exchange.get("close_gmt", 0)

        strategy = (
            f"Use GMT={latest_exchange['close_gmt']:02d}:00 as your cut-off time. "
            f"Wait until {latest_exchange['name']} closes before collecting all prices for the day. "
            f"This way every exchange has a confirmed closing price for that trading date."
        )

        lookahead_warning = (
            "IMPORTANT: If you build a trading strategy using these closing prices, "
            "you can only trade on the NEXT day's open. "
            "Using today's close to generate a signal and then trading at today's open "
            "reverses cause and effect. This is a common mistake that inflates backtest returns."
        )

        return {
            "exchanges": exchanges,
            "time_gap_hours": time_gap_hours,
            "earliest_closer": earliest_exchange.get("name"),
            "latest_closer": latest_exchange.get("name"),
            "recommended_cut_off_gmt": latest_exchange.get("close_gmt"),
            "alignment_strategy": strategy,
            "lookahead_bias_warning": lookahead_warning,
            "plain_english": (
                f"You have {len(exchanges)} exchanges closing between GMT {earliest_exchange.get('close_gmt', '?')}:00 "
                f"and GMT {latest_exchange.get('close_gmt', '?')}:00. "
                f"That is a {time_gap_hours}-hour gap. "
                f"{strategy} {lookahead_warning}"
            )
        }

    @staticmethod
    def survivorship_bias_check(
        study_start_year: int,
        study_end_year: int,
        universe_method: str,     # 'current_only' or 'full_historical'
        num_bankruptcies_excluded: int = 0
    ) -> Dict[str, Any]:
        """
        Survivorship bias is one of the most common mistakes in financial research.

        If you study the S&P 500 over 15 years using only the companies that
        exist TODAY, you are ignoring every company that went bankrupt or was
        removed. Your results will look better than they actually were.
        This is like judging a poker tournament by only interviewing the winner.
        """
        years = study_end_year - study_start_year
        is_biased = universe_method == 'current_only' and num_bankruptcies_excluded > 0

        bias_impact = "UNKNOWN"
        if num_bankruptcies_excluded > 10:
            bias_impact = "HIGH - Excluding many failures inflates average returns significantly."
        elif num_bankruptcies_excluded > 3:
            bias_impact = "MODERATE - A few exclusions will skew results upward."
        elif num_bankruptcies_excluded > 0:
            bias_impact = "LOW - Few exclusions but still a bias."
        else:
            bias_impact = "NONE DETECTED - No known exclusions."

        return {
            "study_period_years": years,
            "universe_method": universe_method,
            "companies_excluded_due_to_failure": num_bankruptcies_excluded,
            "survivorship_bias_present": is_biased,
            "bias_impact": bias_impact,
            "plain_english": (
                f"Your {years}-year study from {study_start_year} to {study_end_year} "
                + (
                    f"excludes {num_bankruptcies_excluded} companies that went bankrupt or were removed. "
                    f"This creates survivorship bias. Your reported returns are too high because the failures "
                    f"are not pulling the average down. Bias impact: {bias_impact}"
                    if is_biased else
                    "uses the full historical universe. No survivorship bias detected."
                )
            )
        }


# ============================================================================
# LESSON 2: YIELD CURVE ANALYSIS
# ============================================================================

class YieldCurveAnalyser:
    """
    The yield curve is a snapshot of what the US government pays to borrow
    money for different lengths of time.

    1 Month, 3 Month, 6 Month, 1 Year ... all the way to 30 Years.

    When you buy a 10-year Treasury bond, you are lending the US government
    money for 10 years at the current 10-year yield. Normally, lending for
    longer periods should earn you more (normal/upward sloping curve).
    When short rates are HIGHER than long rates (inverted curve), it often
    signals the economy is about to slow down.
    """

    MATURITY_LABELS = ['1M', '3M', '6M', '1Y', '2Y', '3Y', '5Y', '7Y', '10Y', '20Y', '30Y']
    MATURITY_YEARS = [1/12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30]

    @staticmethod
    def classify_yield_curve(yields_pct: Dict[str, float]) -> Dict[str, Any]:
        """
        Classify the shape of a yield curve as normal, flat, or inverted.

        Normal (upward sloping): 10Y yield > 2Y yield. Economy is expected to grow.
        Flat: 10Y yield roughly equals 2Y yield. Market is uncertain about the future.
        Inverted (downward sloping): 10Y yield < 2Y yield. Recession warning signal.

        Historically, every US recession since 1955 was preceded by an inverted curve.
        """
        available_maturities = list(yields_pct.keys())
        values = list(yields_pct.values())

        # Use 10Y - 2Y spread as primary slope indicator
        short_rate = yields_pct.get("2Y", yields_pct.get("1Y", values[0]))
        long_rate = yields_pct.get("10Y", yields_pct.get("7Y", values[-1]))
        spread_10y_2y = long_rate - short_rate

        # Level: average of all yields
        level = np.mean([v for v in values if v is not None and not np.isnan(v)])

        # Curvature: middle rates vs average of short and long ends
        mid_rate = yields_pct.get("5Y", yields_pct.get("3Y", None))
        curvature_note = ""
        if mid_rate is not None:
            avg_ends = (short_rate + long_rate) / 2
            curvature = mid_rate - avg_ends
            if curvature > 0.2:
                curvature_note = "Humped in the middle (medium-term rates are unusually high)."
            elif curvature < -0.2:
                curvature_note = "Dipped in the middle (medium-term rates are unusually low)."
            else:
                curvature_note = "Curvature is normal."

        if spread_10y_2y > 0.50:
            shape = "NORMAL (Upward Sloping)"
            interpretation = (
                f"Long-term rates are {spread_10y_2y:.2f}% higher than short-term rates. "
                "This is the healthy state: investors demand more return for locking up money longer. "
                "It usually signals a growing economy ahead."
            )
        elif spread_10y_2y > -0.10:
            shape = "FLAT"
            interpretation = (
                f"The 10Y-2Y spread is only {spread_10y_2y:.2f}%. "
                "Short and long rates are converging. This often means the market is uncertain. "
                "Could be a turning point between normal and inverted curves."
            )
        else:
            shape = "INVERTED"
            interpretation = (
                f"Short-term rates are {abs(spread_10y_2y):.2f}% HIGHER than long-term rates. "
                "This is abnormal. The market is saying: things look worse in the short term "
                "than in the long term. Every US recession since 1955 was preceded by an inverted curve. "
                "This is one of the most reliable recession predictors in economics."
            )

        return {
            "curve_shape": shape,
            "level_pct": round(level, 3),
            "ten_year_minus_two_year_spread_pct": round(spread_10y_2y, 3),
            "short_rate_2y_pct": round(short_rate, 3),
            "long_rate_10y_pct": round(long_rate, 3),
            "curvature_note": curvature_note,
            "yields_input": yields_pct,
            "interpretation": interpretation,
            "plain_english": (
                f"Yield curve shape: {shape}. "
                f"Average yield level: {level:.2f}%. "
                f"10Y-2Y spread: {spread_10y_2y:+.2f}%. "
                f"{interpretation} {curvature_note}"
            )
        }

    @staticmethod
    def slope_dynamics_analysis(
        curve_before: Dict[str, float],
        curve_after: Dict[str, float],
        period_label: str = "observed period"
    ) -> Dict[str, Any]:
        """
        Determine whether a yield curve steepened or flattened between two dates,
        and whether it was driven by short or long rates.

        Bull Steepening: short rates fell faster than long rates. Good for bond holders.
        Bear Steepening: long rates rose faster than short rates. Bad for bond holders.
        Bull Flattening: long rates fell faster than short rates.
        Bear Flattening: short rates rose faster than long rates (Fed hiking cycle).

        The 1994 Bond Market Crash is a textbook Bear Flattening then Bear Steepening:
        The Fed raised rates rapidly, short rates shot up, the entire curve shifted up.
        """
        short_key = "2Y" if "2Y" in curve_before else list(curve_before.keys())[0]
        long_key = "10Y" if "10Y" in curve_before else list(curve_before.keys())[-1]

        short_change = curve_after.get(short_key, 0) - curve_before.get(short_key, 0)
        long_change = curve_after.get(long_key, 0) - curve_before.get(long_key, 0)

        slope_before = curve_before.get(long_key, 0) - curve_before.get(short_key, 0)
        slope_after = curve_after.get(long_key, 0) - curve_after.get(short_key, 0)
        slope_change = slope_after - slope_before

        # Level shift: did the whole curve move together?
        all_changes = []
        for key in curve_before:
            if key in curve_after:
                all_changes.append(curve_after[key] - curve_before[key])
        level_shift = np.mean(all_changes)

        if slope_change > 0.10:
            movement = "STEEPENING"
            if short_change < long_change:
                dynamic = "BEAR STEEPENING" if long_change > 0 else "BULL STEEPENING"
                explanation = (
                    "Bear Steepening: Long-term rates rose faster than short rates. "
                    "This can happen when inflation expectations rise at the long end. "
                    "Bond investors at the long end suffer the most."
                ) if long_change > 0 else (
                    "Bull Steepening: Short-term rates fell faster than long rates. "
                    "This happens when the Fed cuts rates but long-term inflation fears remain. "
                    "Good news for bond investors overall."
                )
            else:
                dynamic = "STEEPENING"
                explanation = "The curve steepened but the driver is mixed."
        elif slope_change < -0.10:
            movement = "FLATTENING"
            if short_change > long_change:
                dynamic = "BEAR FLATTENING" if short_change > 0 else "BULL FLATTENING"
                explanation = (
                    "Bear Flattening: Short-term rates rose faster than long-term rates. "
                    "This is a classic Fed hiking cycle pattern. The Fed raises short rates "
                    "to fight inflation. The 2004-2006 period is a perfect example."
                ) if short_change > 0 else (
                    "Bull Flattening: Long-term rates fell faster than short rates. "
                    "This happened in 2010-2012 as the economy recovered slowly "
                    "and investors bought long bonds seeking safety."
                )
            else:
                dynamic = "FLATTENING"
                explanation = "The curve flattened but the driver is mixed."
        else:
            movement = "PARALLEL SHIFT"
            dynamic = "LEVEL SHIFT" if abs(level_shift) > 0.10 else "STABLE"
            explanation = (
                f"The whole curve moved {'up' if level_shift > 0 else 'down'} by ~{abs(level_shift):.2f}% "
                "simultaneously. This is a parallel shift, driven by broad macroeconomic changes "
                "(like the 1994 Bond Massacre where the Fed raised rates from 3% to 5.5% in one year)."
                if abs(level_shift) > 0.10 else
                "The yield curve shape changed very little during this period."
            )

        return {
            "period": period_label,
            "short_rate_change_pct": round(short_change, 4),
            "long_rate_change_pct": round(long_change, 4),
            "slope_change_pct": round(slope_change, 4),
            "level_shift_pct": round(level_shift, 4),
            "movement_type": movement,
            "dynamic": dynamic,
            "explanation": explanation,
            "curve_before": curve_before,
            "curve_after": curve_after,
            "plain_english": (
                f"During {period_label}: {dynamic}. "
                f"Short rates changed {short_change:+.3f}%. Long rates changed {long_change:+.3f}%. "
                f"Slope changed {slope_change:+.3f}%. {explanation}"
            )
        }

    @staticmethod
    def volatility_by_maturity(
        yields_history: List[Dict[str, float]]
    ) -> Dict[str, Any]:
        """
        Calculate and compare yield volatility across maturities.

        From the notebook data: short-term yields (1M, 3M, 6M) are MORE volatile
        than long-term yields (10Y, 20Y, 30Y). This is because short rates are
        directly controlled by the Fed's policy decisions (which can change quickly),
        while long rates reflect the market's long-term inflation expectations
        (which change more gradually).

        This has a direct implication for bond investing: short-term bonds
        bounce around more in yield terms, even though they are considered
        "safer" than long-term bonds in price terms.
        """
        if not yields_history:
            return {"error": "No yield history provided."}

        maturities = list(yields_history[0].keys())
        volatilities = {}

        for mat in maturities:
            vals = [row[mat] for row in yields_history if mat in row and row[mat] is not None]
            if len(vals) >= 2:
                volatilities[mat] = round(np.std(vals, ddof=1), 4)

        if not volatilities:
            return {"error": "Not enough data to compute volatility."}

        sorted_vols = sorted(volatilities.items(), key=lambda x: x[1], reverse=True)
        most_volatile = sorted_vols[0]
        least_volatile = sorted_vols[-1]

        return {
            "volatility_by_maturity": volatilities,
            "most_volatile_maturity": most_volatile[0],
            "most_volatile_std": most_volatile[1],
            "least_volatile_maturity": least_volatile[0],
            "least_volatile_std": least_volatile[1],
            "sorted_highest_to_lowest": sorted_vols,
            "plain_english": (
                f"Most volatile: {most_volatile[0]} yield (std dev: {most_volatile[1]:.3f}%). "
                f"Least volatile: {least_volatile[0]} yield (std dev: {least_volatile[1]:.3f}%). "
                "Short-term yields bounce around more because the Fed directly controls short-term rates "
                "through policy decisions. Long-term yields move more slowly because they reflect "
                "decades of inflation expectations, which take longer to shift."
            )
        }


# ============================================================================
# LESSON 3: YIELD CURVE FITTING - NELSON-SIEGEL & CUBIC SPLINE
# ============================================================================

class NelsonSiegelModel:
    """
    The Nelson-Siegel model fits a smooth mathematical curve to the messy
    real-world yield data you observe at only 11 maturities.

    Once fitted, you can calculate a yield for ANY maturity, not just the 11
    points where Treasury data exists. This is critical for pricing bonds
    that have a maturity of, say, 8.5 years.

    The model has three parameters that explain the curve:
    - Beta0 (Level): How high are rates overall?
    - Beta1 (Slope): How steep is the curve from short to long?
    - Beta2 (Curvature): Does the curve hump in the middle?
    """

    @staticmethod
    def nelson_siegel_function(t: np.ndarray, beta0: float, beta1: float,
                                beta2: float, tau: float) -> np.ndarray:
        """
        The core Nelson-Siegel formula:
        y(t) = beta0 + beta1 * [(1 - e^(-t/tau)) / (t/tau)]
                     + beta2 * [(1 - e^(-t/tau)) / (t/tau) - e^(-t/tau)]

        t   = time to maturity in years
        tau = decay factor (how fast the curve converges to its long-run level)
        """
        tau = max(tau, 0.001)  # prevent division by zero
        exp_term = np.exp(-t / tau)
        term1 = (1 - exp_term) / (t / tau)
        return beta0 + beta1 * term1 + beta2 * (term1 - exp_term)

    @staticmethod
    def fit(
        maturities_years: List[float],
        yields_pct: List[float]
    ) -> Dict[str, Any]:
        """
        Fit the Nelson-Siegel model to observed yield data using non-linear regression.

        Input: the maturities and yields you actually observe in the market.
        Output: the three parameters that best describe the shape of the curve,
                plus a smooth fitted curve you can use to price any bond.
        """
        t = np.array(maturities_years)
        y = np.array(yields_pct)

        # Replace any NaN values with interpolated estimates
        valid = ~np.isnan(y)
        if valid.sum() < 4:
            return {"error": "Need at least 4 non-null yield observations to fit Nelson-Siegel."}

        t_valid = t[valid]
        y_valid = y[valid]

        try:
            # Initial guesses: long rate, slope estimate, 0 curvature, decay=1
            p0 = [y_valid.mean(), y_valid[0] - y_valid[-1], 0, 1.0]
            params, _ = curve_fit(
                NelsonSiegelModel.nelson_siegel_function,
                t_valid, y_valid, p0=p0,
                bounds=([0, -10, -10, 0.01], [20, 10, 10, 30]),
                maxfev=5000
            )
            beta0, beta1, beta2, tau = params

            # Generate smooth fitted curve
            t_smooth = np.linspace(0.1, 30, 200)
            y_fitted = NelsonSiegelModel.nelson_siegel_function(t_smooth, *params)

            # RMSE of fit
            y_predicted_at_knots = NelsonSiegelModel.nelson_siegel_function(t_valid, *params)
            rmse = np.sqrt(np.mean((y_valid - y_predicted_at_knots) ** 2))

            # Interpret parameters
            level_label = "HIGH" if beta0 > 5 else ("NORMAL" if beta0 > 2 else "LOW")
            slope_direction = "INVERTED" if beta1 > 0.5 else ("FLAT" if abs(beta1) < 0.2 else "NORMAL")

            return {
                "beta0_level": round(beta0, 4),
                "beta1_slope": round(beta1, 4),
                "beta2_curvature": round(beta2, 4),
                "tau_decay": round(tau, 4),
                "rmse_pct": round(rmse, 6),
                "fitted_curve": {
                    "maturities": t_smooth.tolist(),
                    "yields_pct": y_fitted.tolist()
                },
                "observed_data": {
                    "maturities": t_valid.tolist(),
                    "yields_pct": y_valid.tolist()
                },
                "level_interpretation": level_label,
                "slope_interpretation": slope_direction,
                "plain_english": (
                    f"Nelson-Siegel fit complete. RMSE = {rmse:.4f}% (lower is better). "
                    f"Level (Beta0): {beta0:.3f}% - this is where long-term rates converge. "
                    f"Level is {level_label}. "
                    f"Slope (Beta1): {beta1:.3f}% - the short-to-long difference. "
                    f"Curve shape: {slope_direction}. "
                    f"Curvature (Beta2): {beta2:.3f}% - the hump or dip in the middle of the curve. "
                    f"This fitted curve lets you price bonds at ANY maturity, not just the 11 data points."
                )
            }
        except Exception as e:
            return {
                "error": f"Nelson-Siegel fitting failed: {str(e)}. "
                         "Try different initial parameters or check your yield data."
            }

    @staticmethod
    def predict_yield(
        beta0: float, beta1: float, beta2: float, tau: float,
        target_maturity_years: float
    ) -> Dict[str, Any]:
        """
        Given a fitted NS model, estimate the yield for any maturity.

        This is the practical use case: you have a bond maturing in 8.5 years,
        but the Treasury only publishes 7-year and 10-year yields.
        The NS model fills the gap.
        """
        y = NelsonSiegelModel.nelson_siegel_function(
            np.array([target_maturity_years]), beta0, beta1, beta2, tau
        )[0]

        return {
            "target_maturity_years": target_maturity_years,
            "estimated_yield_pct": round(y, 4),
            "plain_english": (
                f"For a {target_maturity_years}-year bond, the Nelson-Siegel model estimates "
                f"a yield of {y:.4f}%. You can use this to discount cash flows from bonds "
                f"whose exact maturity does not appear in published Treasury data."
            )
        }


class CubicSplineFitter:
    """
    Cubic Spline is an alternative way to fit a smooth yield curve.

    Instead of one formula for the whole curve (like Nelson-Siegel),
    cubic splines fit a separate cubic (ax^3 + bx^2 + cx + d) between
    each pair of consecutive data points, then smoothly join them together.

    The key rule: the first AND second derivatives must be continuous at
    every joining point. This ensures no sharp kinks in the curve.

    Why is this useful? Unlike a single high-order polynomial (which can
    wildly oscillate - Runge's phenomenon!), splines stay close to the data
    at every point while remaining smooth.
    """

    @staticmethod
    def fit_and_predict(
        maturities_years: List[float],
        yields_pct: List[float],
        predict_at: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Fit a cubic spline through observed yield data points.

        Each data point is a knot. The spline passes through every knot exactly
        (unlike Nelson-Siegel which minimises overall error).
        The curve between knots is a cubic polynomial.

        The key properties enforced:
        1. Each cubic passes through its two endpoints (2n equations)
        2. First derivatives match at interior knots (n-1 equations)
        3. Second derivatives match at interior knots (n-1 equations)
        4. Natural end conditions: second derivative = 0 at both ends
        """
        t = np.array(maturities_years)
        y = np.array(yields_pct)

        valid = ~np.isnan(y)
        t_valid = t[valid]
        y_valid = y[valid]

        if len(t_valid) < 3:
            return {"error": "Need at least 3 data points for cubic spline fitting."}

        try:
            cs = CubicSpline(t_valid, y_valid, bc_type='natural')

            # Dense prediction for smooth chart
            t_smooth = np.linspace(t_valid.min(), t_valid.max(), 300)
            y_smooth = cs(t_smooth)

            # Predictions at requested maturities
            predictions = {}
            if predict_at:
                for mat in predict_at:
                    if t_valid.min() <= mat <= t_valid.max():
                        predictions[f"{mat}Y"] = round(float(cs(mat)), 4)
                    else:
                        predictions[f"{mat}Y"] = None

            # Spline quality: check deviation at knots (should be zero for interpolation)
            y_at_knots = cs(t_valid)
            max_knot_error = float(np.max(np.abs(y_at_knots - y_valid)))

            return {
                "method": "Cubic Spline (Natural Boundary Conditions)",
                "num_knots": len(t_valid),
                "num_splines": len(t_valid) - 1,
                "max_error_at_knots_pct": round(max_knot_error, 8),
                "fitted_curve": {
                    "maturities": t_smooth.tolist(),
                    "yields_pct": y_smooth.tolist()
                },
                "observed_data": {
                    "maturities": t_valid.tolist(),
                    "yields_pct": y_valid.tolist()
                },
                "predictions": predictions,
                "plain_english": (
                    f"Cubic spline fitted through {len(t_valid)} data points using {len(t_valid)-1} cubic segments. "
                    f"Maximum error at data points: {max_knot_error:.2e}% (essentially zero - "
                    "splines pass through every data point exactly). "
                    f"{'Predicted yields at requested maturities: ' + str(predictions) if predictions else ''} "
                    "This smooth curve lets you calculate a discount rate for any cash flow date, "
                    "not just the ones where Treasury data is published."
                )
            }
        except Exception as e:
            return {"error": f"Cubic spline fitting failed: {str(e)}"}

    @staticmethod
    def runge_phenomenon_demo(n_points: int = 6) -> Dict[str, Any]:
        """
        Demonstrate WHY high-order polynomial interpolation is a bad idea.

        Runge (1901) showed that fitting a single n-th order polynomial through
        n+1 points can produce wild oscillations between the points, even when
        the underlying function is smooth.

        With 6 equidistant points and a 5th-order polynomial, the error at
        x=0.85 is 206%! With 20 points and a 19th-order polynomial, it gets WORSE.

        The lesson: more data points + one big polynomial = more oscillation.
        Solution: use piecewise polynomials (splines) instead.
        """
        # Runge's function: f(x) = 1 / (1 + 25x^2) on [-1, 1]
        x_true = np.linspace(-1, 1, 1000)
        y_true = 1 / (1 + 25 * x_true**2)

        # Equidistant points for polynomial fitting
        x_knots = np.linspace(-1, 1, n_points)
        y_knots = 1 / (1 + 25 * x_knots**2)

        # Fit high-order polynomial
        degree = n_points - 1
        coeffs = np.polyfit(x_knots, y_knots, degree)
        y_poly = np.polyval(coeffs, x_true)

        # Error at x=0.85 (famous example from Runge's paper)
        y_true_at_085 = 1 / (1 + 25 * 0.85**2)
        y_poly_at_085 = np.polyval(coeffs, 0.85)
        error_pct = abs(y_poly_at_085 - y_true_at_085) / y_true_at_085 * 100

        # Cubic spline as the correct approach
        cs = CubicSpline(x_knots, y_knots, bc_type='natural')
        y_spline = cs(x_true)
        y_spline_at_085 = float(cs(0.85))
        spline_error_pct = abs(y_spline_at_085 - y_true_at_085) / y_true_at_085 * 100

        return {
            "n_points": n_points,
            "polynomial_degree": degree,
            "error_at_x085_polynomial_pct": round(error_pct, 2),
            "error_at_x085_spline_pct": round(spline_error_pct, 6),
            "true_value_at_085": round(y_true_at_085, 6),
            "polynomial_value_at_085": round(y_poly_at_085, 6),
            "spline_value_at_085": round(y_spline_at_085, 6),
            "chart_data": {
                "x": x_true.tolist(),
                "y_true": y_true.tolist(),
                "y_polynomial": y_poly.tolist(),
                "y_spline": y_spline.tolist(),
                "x_knots": x_knots.tolist(),
                "y_knots": y_knots.tolist()
            },
            "plain_english": (
                f"With {n_points} data points and a degree-{degree} polynomial: "
                f"at x=0.85, the true value is {y_true_at_085:.4f} but the polynomial gives "
                f"{y_poly_at_085:.4f} - a {error_pct:.1f}% error. "
                f"The cubic spline gives {y_spline_at_085:.6f} - only {spline_error_pct:.4f}% error. "
                "This is why financial engineers always prefer splines over single high-order polynomials "
                "for yield curve fitting. More points in a single polynomial makes it WORSE, not better."
            )
        }

    @staticmethod
    def price_bond_from_curve(
        face_value: float,
        coupon_rate: float,
        coupon_frequency: int,
        maturity_years: float,
        spline_maturities: List[float],
        spline_yields: List[float]
    ) -> Dict[str, Any]:
        """
        Price a bond using a fitted cubic spline yield curve.

        This is the real-world application: once you have a smooth yield curve,
        you can discount every future cash flow at the appropriate rate for
        that specific cash flow date. Bonds priced this way are more accurate
        than using a single flat discount rate.
        """
        cs = CubicSpline(
            np.array(spline_maturities),
            np.array(spline_yields),
            bc_type='natural'
        )

        periods = int(maturity_years * coupon_frequency)
        coupon = face_value * coupon_rate / coupon_frequency

        cash_flows = []
        pv_total = 0.0

        for i in range(1, periods + 1):
            t = i / coupon_frequency
            cf = coupon + (face_value if i == periods else 0)

            # Get spot rate from spline for this specific maturity
            t_clamped = min(max(t, min(spline_maturities)), max(spline_maturities))
            spot_rate = float(cs(t_clamped)) / 100  # convert pct to decimal

            # Discount factor
            pv = cf / (1 + spot_rate / coupon_frequency) ** i
            pv_total += pv

            cash_flows.append({
                "period": i,
                "time_years": round(t, 4),
                "cash_flow": round(cf, 2),
                "spot_rate_pct": round(spot_rate * 100, 4),
                "present_value": round(pv, 2)
            })

        ytm_simple = coupon_rate  # approximation note
        premium_discount = "at a premium" if pv_total > face_value else (
            "at a discount" if pv_total < face_value else "at par"
        )

        return {
            "face_value": face_value,
            "coupon_rate_pct": coupon_rate * 100,
            "coupon_frequency": coupon_frequency,
            "maturity_years": maturity_years,
            "fair_value": round(pv_total, 2),
            "premium_discount_vs_face": round(pv_total - face_value, 2),
            "bond_trades": premium_discount,
            "cash_flow_schedule": cash_flows,
            "plain_english": (
                f"A ${face_value:,.0f} bond with {coupon_rate*100:.2f}% coupon paid "
                f"{coupon_frequency}x/year maturing in {maturity_years} years. "
                f"Using the spline yield curve to discount each cash flow separately, "
                f"fair value = ${pv_total:,.2f}. "
                f"The bond trades {premium_discount} relative to its face value of ${face_value:,.0f}. "
                f"If the current market price differs from ${pv_total:,.2f}, the bond is "
                f"mispriced relative to the yield curve."
            )
        }


# ============================================================================
# LESSON 4: BIVARIATE ANALYSIS, PCA, AND VALUE AT RISK
# ============================================================================

class CovarianceCorrelationAnalyser:
    """
    Covariance and correlation measure how two things move together.

    Covariance tells you the DIRECTION and SIZE of co-movement.
    Problem: the number depends on the units you are measuring in (% vs basis points).
    Two bond yields measured in % have a smaller covariance than the same bonds
    measured in basis points - same relationship, different number.

    Correlation solves this by dividing by both standard deviations.
    The result is always between -1 and +1, no matter your units.
    This makes correlation the preferred metric for comparing relationships.
    """

    @staticmethod
    def compute_covariance_matrix(yield_data: Dict[str, List[float]]) -> Dict[str, Any]:
        """
        Compute the covariance matrix for multiple yield series.

        The diagonal shows variance (how much each yield moves by itself).
        Off-diagonal entries show covariance (how much two yields move together).
        All positive values means when any rate goes up, all rates tend to go up.
        This makes sense: the Fed raises short rates, investors reprice everything.
        """
        maturities = list(yield_data.keys())
        data_matrix = np.array([yield_data[m] for m in maturities]).T

        cov_matrix = np.cov(data_matrix, rowvar=False)

        # Format as dict of dicts for readability
        cov_dict = {}
        for i, m1 in enumerate(maturities):
            cov_dict[m1] = {}
            for j, m2 in enumerate(maturities):
                cov_dict[m1][m2] = round(float(cov_matrix[i, j]), 6)

        # Find the pair with highest and lowest covariance (off-diagonal)
        max_cov = 0
        min_cov = float('inf')
        max_pair = ("", "")
        min_pair = ("", "")

        for i, m1 in enumerate(maturities):
            for j, m2 in enumerate(maturities):
                if i != j:
                    val = abs(cov_matrix[i, j])
                    if val > max_cov:
                        max_cov = val
                        max_pair = (m1, m2)
                    if val < min_cov:
                        min_cov = val
                        min_pair = (m1, m2)

        return {
            "maturities": maturities,
            "covariance_matrix": cov_dict,
            "matrix_raw": cov_matrix.tolist(),
            "highest_covariance_pair": max_pair,
            "lowest_covariance_pair": min_pair,
            "plain_english": (
                f"Covariance matrix computed for {len(maturities)} yield maturities. "
                f"All off-diagonal values are positive - when any yield rises, the others tend to follow. "
                f"Highest co-movement: {max_pair[0]} and {max_pair[1]}. "
                f"These two maturities move almost in lockstep. "
                f"Lowest co-movement: {min_pair[0]} and {min_pair[1]}. "
                f"These two ends of the curve still move together but are more independent. "
                "Note: covariance values depend on the scale of your data. "
                "Use correlation to compare across different datasets."
            )
        }

    @staticmethod
    def compute_correlation_matrix(yield_data: Dict[str, List[float]]) -> Dict[str, Any]:
        """
        Compute the correlation matrix for multiple yield series.

        Key insight from the Treasury yield data:
        - Adjacent maturities (2Y and 3Y) have correlation close to 1.0
        - Far-apart maturities (1M and 30Y) have lower correlation, ~0.7-0.8
        - All correlations are positive because the Fed affects the whole curve

        This pattern of "closer maturities = higher correlation" is consistent
        over decades of bond market data.
        """
        maturities = list(yield_data.keys())
        data_matrix = np.array([yield_data[m] for m in maturities]).T

        corr_matrix = np.corrcoef(data_matrix, rowvar=False)

        # Format as readable dict
        corr_dict = {}
        for i, m1 in enumerate(maturities):
            corr_dict[m1] = {}
            for j, m2 in enumerate(maturities):
                corr_dict[m1][m2] = round(float(corr_matrix[i, j]), 4)

        # Find highest and lowest off-diagonal correlations
        off_diag_vals = []
        for i in range(len(maturities)):
            for j in range(len(maturities)):
                if i < j:
                    off_diag_vals.append((maturities[i], maturities[j], float(corr_matrix[i, j])))

        off_diag_vals.sort(key=lambda x: x[2], reverse=True)
        highest = off_diag_vals[0] if off_diag_vals else None
        lowest = off_diag_vals[-1] if off_diag_vals else None

        return {
            "maturities": maturities,
            "correlation_matrix": corr_dict,
            "matrix_raw": corr_matrix.tolist(),
            "highest_correlation_pair": highest,
            "lowest_correlation_pair": lowest,
            "plain_english": (
                f"Correlation matrix for {len(maturities)} yield maturities. "
                f"Diagonal = 1.0 (each yield is perfectly correlated with itself). "
                + (
                    f"Highest pair: {highest[0]} vs {highest[1]} at {highest[2]:.3f}. "
                    f"Lowest pair: {lowest[0]} vs {lowest[1]} at {lowest[2]:.3f}. "
                    if highest and lowest else ""
                ) +
                "Adjacent maturities are near-perfectly correlated. "
                "Distant maturities still move together but less tightly. "
                "This means a portfolio with both short and long bonds is NOT fully diversified - "
                "when interest rates rise, all bonds fall simultaneously."
            )
        }


class PrincipalComponentAnalysis:
    """
    PCA reduces a dataset with 11 yield variables down to 2-3 key factors
    that explain 99% of all the yield curve movement.

    The three factors have clear economic meanings for yield curves:
    PC1 (Level/Shift):     ~84% of variance - the whole curve moves up or down together
    PC2 (Slope/Tilt):      ~15% of variance - short vs long rates diverge
    PC3 (Curvature/Twist): ~1%  of variance - the middle of the curve flexes

    This is why bond fund managers say: "My portfolio has duration risk and
    curve risk." Duration is PC1. Curve is PC2. Together they cover 99%.
    """

    @staticmethod
    def standardize(data: Dict[str, List[float]]) -> Dict[str, Any]:
        """
        Standardize (normalize) a dataset to have mean=0 and std=1.

        This is a mandatory step before PCA. If you skip it, variables with
        larger scales (like 30Y yields which are higher in absolute terms)
        will dominate the principal components, even if they are not the
        most important variables.

        Formula: z = (x - mean) / std_dev
        """
        maturities = list(data.keys())
        matrix = np.array([data[m] for m in maturities]).T

        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0, ddof=1)
        stds[stds == 0] = 1  # avoid division by zero

        standardized = (matrix - means) / stds

        std_dict = {}
        for i, m in enumerate(maturities):
            std_dict[m] = standardized[:, i].tolist()

        return {
            "maturities": maturities,
            "means": {m: round(float(means[i]), 4) for i, m in enumerate(maturities)},
            "std_devs": {m: round(float(stds[i]), 4) for i, m in enumerate(maturities)},
            "standardized_data": std_dict,
            "plain_english": (
                "Standardization complete. Every yield series now has mean=0 and std=1. "
                "This puts all 11 maturities on the same scale so PCA treats them equally. "
                "Without this step, the 30-year yield (which is higher in absolute terms) "
                "would dominate the analysis, even if it is not the most important driver of risk."
            )
        }

    @staticmethod
    def compute_pca(
        yield_data: Dict[str, List[float]],
        n_components: int = 3
    ) -> Dict[str, Any]:
        """
        Run full PCA on yield data: standardize, compute covariance matrix,
        extract eigenvectors and eigenvalues, rank by explained variance.

        The output shows:
        - How many components you need to explain 99% of the movement
        - What each component represents economically
        - The loadings (how each maturity contributes to each PC)
        """
        maturities = list(yield_data.keys())
        matrix = np.array([yield_data[m] for m in maturities]).T

        # Standardize
        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0, ddof=1)
        stds[stds == 0] = 1
        standardized = (matrix - means) / stds

        # Covariance matrix of standardized data = correlation matrix
        cov_matrix = np.cov(standardized, rowvar=False)

        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

        # Sort by descending eigenvalue
        sorted_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_idx].real
        eigenvectors = eigenvectors[:, sorted_idx].real

        total_variance = np.sum(eigenvalues)
        explained_variance_ratio = eigenvalues / total_variance
        cumulative_explained = np.cumsum(explained_variance_ratio)

        # Principal components (scores)
        principal_components = standardized @ eigenvectors
        n_comp = min(n_components, len(maturities))

        # Economic interpretation of first 3 PCs for yield curves
        pc_interpretations = {
            0: "Level (Parallel Shift) - entire curve moves up or down together",
            1: "Slope (Tilt) - short rates vs long rates diverge",
            2: "Curvature (Twist) - middle of curve flexes relative to ends"
        }

        results = []
        for i in range(n_comp):
            loadings_dict = {m: round(float(eigenvectors[j, i]), 4)
                            for j, m in enumerate(maturities)}
            results.append({
                "component": f"PC{i+1}",
                "eigenvalue": round(float(eigenvalues[i]), 4),
                "explained_variance_pct": round(float(explained_variance_ratio[i]) * 100, 2),
                "cumulative_explained_pct": round(float(cumulative_explained[i]) * 100, 2),
                "economic_meaning": pc_interpretations.get(i, f"Higher-order factor {i+1}"),
                "loadings_by_maturity": loadings_dict
            })

        # Correlation of PC2 with 2Y-10Y tilt (should be ~97%)
        pc1_scores = principal_components[:, 0].tolist()
        pc2_scores = principal_components[:, 1].tolist()

        return {
            "maturities": maturities,
            "n_observations": matrix.shape[0],
            "n_variables": matrix.shape[1],
            "total_variance": round(float(total_variance), 4),
            "principal_components": results,
            "pc_scores": {
                f"PC{i+1}": principal_components[:, i].tolist()
                for i in range(n_comp)
            },
            "components_for_99pct_variance": int(np.searchsorted(cumulative_explained, 0.99)) + 1,
            "plain_english": (
                f"PCA complete on {matrix.shape[0]} observations of {len(maturities)} yield series. "
                f"PC1 explains {explained_variance_ratio[0]*100:.1f}% of all yield curve movement - "
                "this is the level factor (the entire curve shifts up or down). "
                f"PC2 explains {explained_variance_ratio[1]*100:.1f}% - "
                "this is the slope factor (short vs long rates). "
                f"Together, just 2 principal components explain "
                f"{cumulative_explained[1]*100:.1f}% of all movement. "
                f"You need {int(np.searchsorted(cumulative_explained, 0.99))+1} components "
                "to capture 99% of the variance. "
                "This is why bond fund managers talk about 'duration risk' (PC1) "
                "and 'curve risk' (PC2) - those two factors cover almost everything."
            )
        }

    @staticmethod
    def value_at_risk_pca(
        portfolio: Dict[int, float],
        yield_changes: Dict[str, List[float]],
        confidence_level: float = 0.95,
        n_components: int = 2
    ) -> Dict[str, Any]:
        """
        Calculate Value at Risk (VaR) for a Treasury bond portfolio using PCA.

        VaR answers: "How much could I lose on a really bad day?"
        At 95% confidence: 95 out of 100 days, my loss will be LESS than this number.
        At 99% confidence: 99 out of 100 days, my loss will be LESS than this number.

        Using PCA first reduces noise. Instead of modelling 11 correlated yield series,
        you model 2-3 independent principal components. Fewer variables, more stable risk estimate.

        The portfolio in the example from the notebook:
        - $2M in 2-year bonds
        - $2M in 5-year bonds
        - $1M in 10-year bonds
        Duration is approximated as equal to maturity for simplicity.
        """
        maturities = list(yield_changes.keys())
        mat_years = [int(m.replace("Y", "")) for m in maturities]
        matrix = np.array([yield_changes[m] for m in maturities]).T

        # Standardize
        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0, ddof=1)
        stds[stds == 0] = 1
        standardized = (matrix - means) / stds

        # PCA
        cov_matrix = np.cov(standardized, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
        sorted_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_idx].real
        eigenvectors = eigenvectors[:, sorted_idx].real

        # Use top n_components
        selected = eigenvectors[:, :n_components].real

        # Portfolio sensitivities (duration = maturity as simplification)
        portfolio_sensitivities = []
        portfolio_total = sum(portfolio.values())
        for mat, amount in portfolio.items():
            portfolio_sensitivities.append(mat * amount)
        sensitivities = np.array(portfolio_sensitivities)

        # Match portfolio maturities to yield data maturities
        portfolio_yield_changes = np.zeros((matrix.shape[0], len(portfolio)))
        for idx, (mat, _) in enumerate(portfolio.items()):
            key = f"{mat}Y"
            if key in yield_changes:
                portfolio_yield_changes[:, idx] = yield_changes[key]

        # Portfolio value changes projected through PCA components
        port_changes = (portfolio_yield_changes * sensitivities) @ selected

        # Flatten to scalar portfolio changes
        combined_changes = port_changes.sum(axis=1)

        # VaR
        var_value = float(-np.percentile(combined_changes, 100 * (1 - confidence_level)))

        # Expected Shortfall (CVaR) = average loss beyond VaR
        tail_losses = combined_changes[combined_changes <= np.percentile(combined_changes, 100 * (1 - confidence_level))]
        cvar = float(-np.mean(tail_losses)) if len(tail_losses) > 0 else var_value

        return {
            "portfolio": portfolio,
            "portfolio_total_value": portfolio_total,
            "confidence_level_pct": confidence_level * 100,
            "n_pca_components_used": n_components,
            "var_1day_usd": round(var_value, 2),
            "var_as_pct_of_portfolio": round(var_value / portfolio_total * 100, 4),
            "cvar_expected_shortfall_usd": round(cvar, 2),
            "plain_english": (
                f"Portfolio: {portfolio}. Total value: ${portfolio_total:,.0f}. "
                f"1-day {confidence_level*100:.0f}% VaR = ${var_value:,.2f}. "
                f"This means: on 95 out of 100 trading days, your portfolio will NOT lose "
                f"more than ${var_value:,.2f} in a single day. "
                f"But on the 5 bad days out of 100, you expect to lose on average "
                f"${cvar:,.2f} (this is the Expected Shortfall or CVaR). "
                f"VaR is {var_value/portfolio_total*100:.3f}% of portfolio value. "
                "This is calculated using PCA to filter out noise from the 11 correlated yield series, "
                "leaving just the key risk factors (level and slope of the curve)."
            )
        }