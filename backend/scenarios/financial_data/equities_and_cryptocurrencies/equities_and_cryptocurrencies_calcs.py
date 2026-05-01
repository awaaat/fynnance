"""
equities_and_cryptocurrencies_calcs.py
================================================================================
WQU Financial Data M2 - Equities and Cryptocurrencies
Full implementation of Lessons 1, 2, and 3.

Lesson 1: Financial Asset Data
    - Investment return comparison (simple & log returns)
    - Annualized returns via geometric mean
    - Volatility metrics: high-low range, rolling distance, standard deviation
    - Investment comparison engine across asset classes

Lesson 2: Financial Asset & Return Analysis
    - Variance and standard deviation deep dive
    - Covariance and Pearson correlation matrices
    - Sharpe ratio and downside-only Semivariance
    - Return distribution testing: normality, fat tails, kurtosis
    - Student's t-distribution fitting via MLE

Lesson 3: Special Matrices for Equity Analysis
    - Symmetric matrix verification
    - Covariance/correlation matrix construction and conversion
    - Positive definite / positive semidefinite checks
    - Cholesky factorization
    - Monte Carlo simulation of correlated stock returns

Philosophy: every result returns plain_english insights that are deep,
specific, and tell the user EXACTLY what the number means in their
real financial life. No one-liners. No jargon without explanation.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from scipy import stats
import math


# ============================================================================
# LESSON 1: FINANCIAL ASSET DATA
# ============================================================================

class InvestmentReturnEngine:
    """
    The starting point for understanding any investment is this question:
    if I put money in, how much do I get back, and how rough was the ride?

    This class answers both questions. It handles stocks, ETFs, and
    cryptocurrencies the same way - price goes in, real insight comes out.

    Key distinction: stocks trade Monday to Friday only. Bitcoin trades
    365 days a year, 24 hours a day. This matters enormously when you
    compare them side by side.
    """

    TRADING_DAYS_STOCKS = 252    # NYSE trading days per year
    TRADING_DAYS_CRYPTO = 365    # Crypto never closes

    @staticmethod
    def compute_simple_return(
        initial_price: float,
        final_price: float,
        investment_amount: float = 1000.0
    ) -> Dict[str, Any]:
        """
        Simple return = (final - initial) / initial.

        This is what the newspapers use. It tells you the percentage
        gain or loss on your original investment. Easy to understand,
        but it has a flaw: it does not compound correctly over time.
        That is why professional finance uses log returns instead.

        Example: $1,000 into Amazon in 2019 grew to ~$3,240 by 2024.
        Simple return = (3240 - 1000) / 1000 = 224%.
        """
        if initial_price <= 0:
            return {"error": "Initial price must be greater than zero."}

        shares_purchased = investment_amount / initial_price
        final_value = shares_purchased * final_price
        simple_return = (final_price - initial_price) / initial_price
        profit_loss = final_value - investment_amount

        if simple_return > 1.0:
            verdict = "This investment more than doubled your money."
        elif simple_return > 0.5:
            verdict = "Strong gain. This investment grew by more than half."
        elif simple_return > 0.0:
            verdict = "Positive return. You made money, but modestly."
        elif simple_return > -0.20:
            verdict = "Small loss. You lost less than 20% of your investment."
        else:
            verdict = "Significant loss. This investment destroyed substantial value."

        return {
            "initial_price": round(initial_price, 4),
            "final_price": round(final_price, 4),
            "investment_amount": investment_amount,
            "shares_purchased": round(shares_purchased, 6),
            "final_value": round(final_value, 2),
            "profit_or_loss_usd": round(profit_loss, 2),
            "simple_return_pct": round(simple_return * 100, 3),
            "verdict": verdict,
            "plain_english": (
                f"You invested ${investment_amount:,.2f} and bought {shares_purchased:.4f} shares at "
                f"${initial_price:.2f} each. Those shares are now worth ${final_value:,.2f} "
                f"at ${final_price:.2f} per share. "
                f"Simple return: {simple_return*100:+.2f}%. "
                f"You {'made' if profit_loss >= 0 else 'lost'} ${abs(profit_loss):,.2f}. "
                f"{verdict}"
            )
        }

    @staticmethod
    def compute_log_return(
        initial_price: float,
        final_price: float
    ) -> Dict[str, Any]:
        """
        Log return = ln(final / initial).

        Why do finance professionals prefer log returns?

        1. They add up correctly over time. If a stock rises 10% one day
           and falls 10% the next, a simple return calculation gives you
           back 99% of your money (not 100%) because percentages are
           asymmetric. Log returns do not have this problem.

        2. Many financial models assume returns are normally distributed.
           Log returns are closer to normal than simple returns, which
           makes statistical modelling more reliable.

        3. For small daily moves (under 5%), log returns and simple
           returns are nearly identical. The difference matters most
           over long periods or for assets like Bitcoin that move 10-20%
           in a single day.
        """
        if initial_price <= 0 or final_price <= 0:
            return {"error": "Prices must be greater than zero."}

        log_ret = math.log(final_price / initial_price)
        simple_ret = (final_price - initial_price) / initial_price
        difference = abs(log_ret - simple_ret)

        return {
            "initial_price": round(initial_price, 4),
            "final_price": round(final_price, 4),
            "log_return": round(log_ret, 6),
            "log_return_pct": round(log_ret * 100, 4),
            "simple_return_pct": round(simple_ret * 100, 4),
            "difference_pct": round(difference * 100, 6),
            "plain_english": (
                f"Log return from ${initial_price:.2f} to ${final_price:.2f}: "
                f"{log_ret*100:+.4f}%. "
                f"Simple return: {simple_ret*100:+.4f}%. "
                f"Difference: {difference*100:.6f}%. "
                + (
                    "These numbers are very close - the asset did not move much, "
                    "so both methods give nearly the same answer."
                    if difference < 0.01 else
                    "There is a meaningful gap between log and simple returns. "
                    "This happens when an asset moves a lot in one direction. "
                    "Financial models use log returns here because they are more "
                    "mathematically correct for large moves."
                )
            )
        }

    @staticmethod
    def annualize_returns(
        daily_log_returns: List[float],
        asset_type: str = "stock"
    ) -> Dict[str, Any]:
        """
        Convert daily log returns into an annualized return figure.

        The correct way to annualize daily returns is the geometric mean,
        not the arithmetic mean. The arithmetic mean (simple average) overstates
        performance because it ignores the compounding effect of losses.

        Example: A stock that goes up 50% one year and down 50% the next
        has an arithmetic mean return of 0% - but you actually lost 25% of
        your money. The geometric mean correctly shows -13.4% per year.

        Formula: Annualized = (geometric_mean + 1)^trading_days - 1
        """
        trading_days = InvestmentReturnEngine.TRADING_DAYS_CRYPTO if asset_type == "crypto" else InvestmentReturnEngine.TRADING_DAYS_STOCKS
        n = len(daily_log_returns)
        if n == 0:
            return {"error": "No return data provided."}

        returns_arr = np.array(daily_log_returns)
        # Geometric mean via cumulative product of (1 + r)
        cumulative = np.prod(1 + returns_arr)
        geometric_mean_daily = cumulative ** (1 / n) - 1
        annualized = (geometric_mean_daily + 1) ** trading_days - 1

        arithmetic_mean_daily = float(np.mean(returns_arr))
        arithmetic_annualized = arithmetic_mean_daily * trading_days

        volatility_daily = float(np.std(returns_arr, ddof=1))
        volatility_annualized = volatility_daily * math.sqrt(trading_days)

        return {
            "n_observations": n,
            "asset_type": asset_type,
            "trading_days_used": trading_days,
            "geometric_mean_daily_pct": round(geometric_mean_daily * 100, 6),
            "annualized_return_pct": round(annualized * 100, 4),
            "arithmetic_annualized_pct": round(arithmetic_annualized * 100, 4),
            "overstatement_pct": round((arithmetic_annualized - annualized) * 100, 4),
            "annualized_volatility_pct": round(volatility_annualized * 100, 4),
            "plain_english": (
                f"Based on {n} daily returns ({asset_type}, using {trading_days} trading days/year): "
                f"Annualized return (geometric, correct method): {annualized*100:+.2f}%. "
                f"If you had used the simple average instead: {arithmetic_annualized*100:+.2f}%. "
                f"The simple average overstates performance by {(arithmetic_annualized-annualized)*100:.2f}%. "
                f"Annualized volatility: {volatility_annualized*100:.2f}%. "
                + (
                    "At this volatility, the asset swings significantly. "
                    "A bad year could easily wipe out several good years."
                    if volatility_annualized > 0.30 else
                    "Volatility is moderate. Returns are relatively smooth compared to individual stocks."
                    if volatility_annualized > 0.15 else
                    "Volatility is low. This asset behaves more like a bond than a volatile stock."
                )
            )
        }

    @staticmethod
    def compare_investments(
        assets: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Side-by-side comparison of multiple investments across all volatility metrics.

        This replicates the investCompare() function from the notebook and adds
        much richer interpretation.

        Assets dict format:
        {
          "SP500": {
            "daily_log_returns": [...],
            "prices": [...],
            "asset_type": "stock"
          },
          "Bitcoin": {...}
        }

        The three volatility metrics calculated:
        1. High-Low Range / Current Price: measures the swing over the past year
        2. Moving Average Distance: how far each day's price strays from the 50-day trend
        3. Standard Deviation: the classic statistical volatility measure
        """
        results = {}

        for name, data in assets.items():
            returns = np.array(data.get("daily_log_returns", []))
            prices = np.array(data.get("prices", []))
            asset_type = data.get("asset_type", "stock")
            trading_days = 365 if asset_type == "crypto" else 252

            if len(returns) == 0:
                results[name] = {"error": "No return data."}
                continue

            # 1. High-Low Metric (last 252 days of prices)
            if len(prices) > 0:
                recent_prices = prices[-252:] if len(prices) >= 252 else prices
                high_low = (recent_prices.max() - recent_prices.min()) / prices[-1]
            else:
                high_low = None

            # 2. Moving Average Volatility
            if len(prices) >= 50:
                rolling_avg = np.convolve(prices, np.ones(50)/50, mode='valid')
                # Align: rolling avg starts at index 49
                prices_aligned = prices[49:]
                ma_distances = np.abs(prices_aligned - rolling_avg) / prices_aligned
                ma_vol = float(np.mean(ma_distances))
            else:
                ma_vol = None

            # 3. Standard Deviation of Returns
            std_dev = float(np.std(returns, ddof=1))
            ann_std = std_dev * math.sqrt(trading_days)

            # 4. Average Daily Return
            avg_daily = float(np.mean(returns))
            ann_return = (1 + avg_daily) ** trading_days - 1

            # Sharpe (daily, risk-free = 0)
            sharpe = avg_daily / std_dev if std_dev > 0 else 0

            # Semivariance (downside only)
            below_mean = returns[returns < avg_daily]
            semivariance = float(np.mean((below_mean - avg_daily) ** 2)) if len(below_mean) > 0 else 0
            sortino_denominator = math.sqrt(semivariance) if semivariance > 0 else None
            sortino = (avg_daily / sortino_denominator) if sortino_denominator and sortino_denominator > 0 else None

            results[name] = {
                "high_low_range_normalized": round(high_low, 4) if high_low is not None else None,
                "moving_average_volatility_pct": round(ma_vol * 100, 3) if ma_vol is not None else None,
                "daily_std_dev_pct": round(std_dev * 100, 4),
                "annualized_std_dev_pct": round(ann_std * 100, 4),
                "avg_daily_return_pct": round(avg_daily * 100, 4),
                "annualized_return_pct": round(ann_return * 100, 4),
                "sharpe_ratio_daily": round(sharpe, 5),
                "semivariance": round(semivariance, 8),
                "sortino_ratio_daily": round(sortino, 5) if sortino else None,
                "n_observations": len(returns),
                "asset_type": asset_type
            }

        # Rankings
        valid = {k: v for k, v in results.items() if "error" not in v}
        if valid:
            best_return = max(valid.items(), key=lambda x: x[1]["annualized_return_pct"])
            lowest_vol = min(valid.items(), key=lambda x: x[1]["annualized_std_dev_pct"])
            best_sharpe = max(valid.items(), key=lambda x: x[1]["sharpe_ratio_daily"])
            highest_risk = max(valid.items(), key=lambda x: x[1]["semivariance"])

            summary = (
                f"Comparing {len(valid)} assets. "
                f"Best annualized return: {best_return[0]} at {best_return[1]['annualized_return_pct']:.2f}%. "
                f"Lowest volatility: {lowest_vol[0]} at {lowest_vol[1]['annualized_std_dev_pct']:.2f}% annualized std dev. "
                f"Best risk-adjusted return (Sharpe): {best_sharpe[0]}. "
                f"Highest downside risk (Semivariance): {highest_risk[0]}. "
                f"Remember: the asset with the best return is almost never the safest one. "
                f"Your job is to decide how much volatility you can stomach for each 1% of return."
            )
        else:
            summary = "No valid assets to compare."

        return {
            "assets": results,
            "rankings": {
                "best_return": best_return[0] if valid else None,
                "lowest_volatility": lowest_vol[0] if valid else None,
                "best_risk_adjusted": best_sharpe[0] if valid else None,
            } if valid else {},
            "plain_english": summary
        }

    @staticmethod
    def future_value_projection(
        initial_investment: float,
        avg_daily_log_return: float,
        projection_years: int,
        asset_type: str = "stock"
    ) -> Dict[str, Any]:
        """
        Project what an investment could be worth in the future,
        assuming the historical average daily return continues.

        WARNING: Past returns do not predict future results.
        This is an illustration, not a guarantee.

        The formula uses continuous compounding via the exponential function:
        FV = PV * e^(r * days)

        This is the correct way to compound log returns because log returns
        assume continuous compounding (the same assumption as Black-Scholes).
        """
        trading_days = 365 if asset_type == "crypto" else 252
        total_days = trading_days * projection_years

        fv = initial_investment * math.exp(avg_daily_log_return * total_days)
        total_return_pct = (fv - initial_investment) / initial_investment * 100
        annualized_pct = avg_daily_log_return * trading_days * 100

        if total_return_pct > 1000:
            verdict = "This projection implies extraordinary growth. Treat it as aspirational, not realistic."
        elif total_return_pct > 200:
            verdict = "Strong projected growth. These returns are achievable but not guaranteed."
        elif total_return_pct > 0:
            verdict = "Modest positive projection. Reliable but not spectacular."
        else:
            verdict = "Negative projection. At this return rate, the investment loses value over time."

        return {
            "initial_investment": initial_investment,
            "avg_daily_log_return_pct": round(avg_daily_log_return * 100, 6),
            "annualized_return_pct": round(annualized_pct, 4),
            "projection_years": projection_years,
            "projected_future_value": round(fv, 2),
            "projected_total_return_pct": round(total_return_pct, 2),
            "verdict": verdict,
            "plain_english": (
                f"Starting with ${initial_investment:,.2f} at an average daily log return of "
                f"{avg_daily_log_return*100:.4f}% ({annualized_pct:.2f}% annualized), "
                f"the projected value after {projection_years} years is ${fv:,.2f}. "
                f"That is a {total_return_pct:+.1f}% total return. "
                f"{verdict} "
                f"Note: this assumes continuous compounding and a constant return rate. "
                f"Real markets are far less predictable."
            )
        }


# ============================================================================
# LESSON 2: RETURN ANALYSIS - RISK METRICS AND DISTRIBUTIONS
# ============================================================================

class ReturnRiskAnalyser:
    """
    Once you have returns, the real work begins: measuring risk.

    The most famous risk metric is standard deviation (volatility).
    But standard deviation has a hidden flaw: it treats a big gain
    exactly the same as a big loss. Most investors only care about
    losing money, not about gaining too much.

    This class implements a full risk toolkit:
    - Standard variance and standard deviation
    - Covariance and correlation matrices
    - Sharpe ratio (return per unit of total risk)
    - Semivariance (return per unit of DOWNSIDE risk only)
    - Normality testing (are returns bell-curve shaped?)
    - Fat tail analysis (why the normal assumption breaks down)
    - Student's t-distribution fitting
    """

    @staticmethod
    def compute_variance_and_std(
        returns: List[float],
        asset_name: str = "Asset"
    ) -> Dict[str, Any]:
        """
        Variance and standard deviation of daily returns.

        Variance = average squared distance from the mean.
        Standard deviation = square root of variance (same unit as returns).

        Why square the distances? Because if you just averaged the raw
        differences, positive and negative deviations would cancel out.
        A stock that alternates +5% and -5% would show zero risk.
        Squaring forces all deviations to be positive.

        Why take the square root back? So the answer is in 'percent',
        not in 'percent squared'. Percent squared has no intuitive meaning.
        """
        arr = np.array(returns)
        n = len(arr)
        if n < 2:
            return {"error": "Need at least 2 data points."}

        mean = float(np.mean(arr))
        variance = float(np.var(arr, ddof=1))
        std_dev = float(np.std(arr, ddof=1))
        ann_std = std_dev * math.sqrt(252)

        # Percentage of days with positive returns
        pct_positive = float(np.mean(arr > 0)) * 100

        risk_label = "VERY HIGH" if ann_std > 0.40 else (
            "HIGH" if ann_std > 0.25 else (
            "MODERATE" if ann_std > 0.15 else (
            "LOW" if ann_std > 0.08 else "VERY LOW")))

        return {
            "asset_name": asset_name,
            "n_observations": n,
            "mean_daily_return_pct": round(mean * 100, 6),
            "variance": round(variance, 10),
            "daily_std_dev_pct": round(std_dev * 100, 6),
            "annualized_std_dev_pct": round(ann_std * 100, 4),
            "risk_label": risk_label,
            "pct_days_positive": round(pct_positive, 2),
            "plain_english": (
                f"{asset_name} daily return stats from {n} observations. "
                f"Average daily return: {mean*100:+.4f}%. "
                f"Daily volatility (std dev): {std_dev*100:.4f}%. "
                f"Annualized volatility: {ann_std*100:.2f}% (Risk level: {risk_label}). "
                f"{pct_positive:.1f}% of trading days had positive returns. "
                + (
                    "For context: the S&P 500 historically averages about 15-20% annualized volatility. "
                    f"At {ann_std*100:.1f}%, this asset is {'more' if ann_std > 0.20 else 'less'} volatile than the typical US stock index."
                )
            )
        }

    @staticmethod
    def compute_correlation_and_covariance(
        returns_dict: Dict[str, List[float]]
    ) -> Dict[str, Any]:
        """
        Covariance and correlation matrices across multiple assets.

        Covariance asks: when Asset A goes up, does Asset B also go up?
        Positive covariance = they move together.
        Negative covariance = they move in opposite directions.
        Problem: the SIZE of the number depends on the scale of the data.

        Correlation fixes this by dividing by both standard deviations.
        The result is always between -1 and +1, regardless of scale.
        This lets you compare "how related are Apple and Ford?" versus
        "how related are the S&P 500 and NASDAQ?" on equal footing.

        Portfolio implication: assets with LOW correlation to each other
        reduce total portfolio risk. This is the mathematical reason why
        diversification works.
        """
        asset_names = list(returns_dict.keys())
        matrix = np.array([returns_dict[k] for k in asset_names]).T

        if matrix.shape[0] < 2:
            return {"error": "Need at least 2 observations."}

        cov_matrix = np.cov(matrix, rowvar=False)
        corr_matrix = np.corrcoef(matrix, rowvar=False)

        # Format as readable dicts
        cov_dict = {}
        corr_dict = {}
        for i, a in enumerate(asset_names):
            cov_dict[a] = {asset_names[j]: round(float(cov_matrix[i, j]), 8) for j in range(len(asset_names))}
            corr_dict[a] = {asset_names[j]: round(float(corr_matrix[i, j]), 4) for j in range(len(asset_names))}

        # Off-diagonal pairs
        pairs = []
        for i in range(len(asset_names)):
            for j in range(i + 1, len(asset_names)):
                pairs.append((asset_names[i], asset_names[j], float(corr_matrix[i, j])))

        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        strongest = pairs[0] if pairs else None
        weakest = pairs[-1] if pairs else None

        interpretation = []
        for a, b, c in pairs:
            if c > 0.90:
                label = "move in nearly perfect lockstep"
            elif c > 0.70:
                label = "have a strong positive relationship"
            elif c > 0.40:
                label = "have a moderate positive relationship"
            elif c > 0.10:
                label = "have a weak positive relationship"
            elif c > -0.10:
                label = "are essentially unrelated"
            elif c > -0.40:
                label = "have a weak inverse relationship"
            else:
                label = "tend to move in opposite directions"
            interpretation.append(f"{a} and {b} (corr={c:.3f}): they {label}.")

        return {
            "asset_names": asset_names,
            "covariance_matrix": cov_dict,
            "correlation_matrix": corr_dict,
            "pair_analysis": interpretation,
            "strongest_pair": {"pair": [strongest[0], strongest[1]], "correlation": round(strongest[2], 4)} if strongest else None,
            "weakest_pair": {"pair": [weakest[0], weakest[1]], "correlation": round(weakest[2], 4)} if weakest else None,
            "plain_english": (
                f"Correlation analysis for {len(asset_names)} assets. "
                f"Key pair findings: {'; '.join(interpretation[:3])}. "
                + (
                    f"Portfolio insight: {weakest[0]} and {weakest[1]} have the weakest link "
                    f"(corr={weakest[2]:.3f}). Holding both together gives you better diversification "
                    f"than holding any other pair."
                    if weakest else ""
                ) +
                " For portfolio construction, lower correlation between assets means "
                "the portfolio as a whole is less risky than its individual parts."
            )
        }

    @staticmethod
    def compute_sharpe_ratio(
        returns: List[float],
        risk_free_daily: float = 0.0,
        asset_name: str = "Asset"
    ) -> Dict[str, Any]:
        """
        Sharpe Ratio = (Average Return - Risk-Free Rate) / Standard Deviation.

        This is the single most important ratio in portfolio management.
        It answers: how much return am I earning PER UNIT of risk taken?

        A Sharpe Ratio of 1.0 means: for every 1% of daily volatility
        you accept, you earn 1% of daily return. Higher is better.

        Practical benchmarks:
        - Below 0: The investment is not even beating cash.
        - 0-1: Acceptable but not impressive.
        - 1-2: Good. Institutional investors target this range.
        - Above 2: Excellent. Warren Buffett has averaged around 0.7 annually.

        Flaw: Sharpe uses total standard deviation in the denominator.
        This penalizes upside volatility the same as downside volatility.
        That is unfair. The Sortino ratio (next function) fixes this.
        """
        arr = np.array(returns)
        if len(arr) < 2:
            return {"error": "Need at least 2 data points."}

        avg_return = float(np.mean(arr))
        std_dev = float(np.std(arr, ddof=1))
        sharpe = (avg_return - risk_free_daily) / std_dev if std_dev > 0 else 0

        # Annualize the Sharpe ratio
        ann_sharpe = sharpe * math.sqrt(252)

        if ann_sharpe > 2:
            quality = "EXCEPTIONAL - very few funds achieve this consistently"
        elif ann_sharpe > 1:
            quality = "GOOD - institutional-grade risk-adjusted returns"
        elif ann_sharpe > 0.5:
            quality = "ACCEPTABLE - better than most but room to improve"
        elif ann_sharpe > 0:
            quality = "WEAK - earning very little per unit of risk taken"
        else:
            quality = "NEGATIVE - the volatility is not justified by the returns"

        return {
            "asset_name": asset_name,
            "avg_daily_return_pct": round(avg_return * 100, 6),
            "daily_std_dev_pct": round(std_dev * 100, 6),
            "daily_sharpe_ratio": round(sharpe, 5),
            "annualized_sharpe_ratio": round(ann_sharpe, 4),
            "quality_assessment": quality,
            "plain_english": (
                f"{asset_name} Sharpe Ratio: {ann_sharpe:.4f} (annualized). {quality}. "
                f"Calculation: avg daily return ({avg_return*100:.4f}%) divided by daily volatility ({std_dev*100:.4f}%). "
                f"In plain terms: for every 1% of daily volatility you are accepting, "
                f"you are earning {sharpe*100:.4f}% of return per day. "
                f"A ratio of 1+ means you are being fairly compensated for the risk. "
                f"Below 0.5 means the investment is making you take a lot of risk for very little extra reward."
            )
        }

    @staticmethod
    def compute_semivariance_and_sortino(
        returns: List[float],
        risk_free_daily: float = 0.0,
        asset_name: str = "Asset"
    ) -> Dict[str, Any]:
        """
        Semivariance = variance computed using ONLY the days when returns
        fell BELOW the mean. It ignores all the days when the asset went up.

        Why does this matter? The standard deviation punishes you for being
        too profitable. A stock that bounces between +5% and -0.1% every day
        would look very volatile, but you never actually lose money. Semivariance
        captures what investors actually care about: the bad days.

        The Sortino Ratio uses the square root of semivariance (semi-deviation)
        instead of standard deviation. It is a more honest version of Sharpe.
        """
        arr = np.array(returns)
        if len(arr) < 2:
            return {"error": "Need at least 2 data points."}

        mean_return = float(np.mean(arr))
        below_mean = arr[arr < mean_return]

        if len(below_mean) == 0:
            return {"message": "All returns are above or equal to the mean. No downside risk detected.", "semivariance": 0}

        semivariance = float(np.mean((below_mean - mean_return) ** 2))
        semi_deviation = math.sqrt(semivariance)

        # Sortino ratio (daily, annualized)
        sortino_daily = (mean_return - risk_free_daily) / semi_deviation if semi_deviation > 0 else 0
        sortino_annual = sortino_daily * math.sqrt(252)

        # Compare semivariance to full variance
        full_variance = float(np.var(arr, ddof=1))
        downside_pct = (semivariance / full_variance * 100) if full_variance > 0 else 0

        std_dev = float(np.std(arr, ddof=1))
        sharpe_daily = mean_return / std_dev if std_dev > 0 else 0

        return {
            "asset_name": asset_name,
            "semivariance": round(semivariance, 10),
            "semi_deviation_pct": round(semi_deviation * 100, 6),
            "sortino_ratio_daily": round(sortino_daily, 5),
            "sortino_ratio_annualized": round(sortino_annual, 4),
            "sharpe_ratio_annualized": round(sharpe_daily * math.sqrt(252), 4),
            "downside_as_pct_of_total_variance": round(downside_pct, 2),
            "n_bad_days": len(below_mean),
            "n_total_days": len(arr),
            "plain_english": (
                f"{asset_name} downside risk analysis. "
                f"Semivariance: {semivariance:.8f} (only measuring the {len(below_mean)} bad days out of {len(arr)}). "
                f"Semi-deviation: {semi_deviation*100:.4f}% per day. "
                f"Sortino Ratio (annualized): {sortino_annual:.4f}. "
                f"Sharpe Ratio (annualized): {sharpe_daily*math.sqrt(252):.4f}. "
                + (
                    f"The Sortino is higher than the Sharpe, which is actually GOOD. "
                    f"It means a large part of the volatility comes from big UP days, "
                    f"not big DOWN days. The Sharpe was unfairly penalizing you."
                    if sortino_annual > sharpe_daily * math.sqrt(252) else
                    f"The Sortino is lower than the Sharpe, which means the bad days "
                    f"are disproportionately bad compared to the good days. "
                    f"The downside risk is the real driver of this asset's volatility."
                ) +
                f" {downside_pct:.1f}% of total variance comes from days below the mean return."
            )
        }

    @staticmethod
    def test_normality(
        returns: List[float],
        asset_name: str = "Asset"
    ) -> Dict[str, Any]:
        """
        Test whether daily returns follow a normal (bell curve) distribution.

        This is one of the most important questions in all of quantitative finance.
        Almost every risk model (VaR, Black-Scholes, modern portfolio theory) assumes
        returns are normally distributed. If they are not, those models are wrong.

        The D'Agostino-Pearson test checks both skewness and kurtosis:
        - Skewness: Is the distribution symmetric? Normal = 0.
        - Kurtosis: Are the tails fat? Normal = 3 (excess kurtosis = 0).

        Fat tails (kurtosis > 3) mean that extreme crashes and extreme rallies
        happen more often than the normal distribution predicts. The 2008 crash,
        the 2020 COVID crash, the 1987 Black Monday - these were all supposed to
        be '10-sigma events' under normal distribution. They should happen once
        every billions of years. They happened in our lifetimes.
        """
        arr = np.array(returns)
        n = len(arr)
        if n < 20:
            return {"error": "Need at least 20 data points for a reliable normality test."}

        mean = float(np.mean(arr))
        std_dev = float(np.std(arr, ddof=1))

        # D'Agostino-Pearson normality test
        statistic, p_value = stats.normaltest(arr)

        # Jarque-Bera test
        jb_stat, jb_pvalue = stats.jarque_bera(arr)

        # Skewness and Kurtosis
        skewness = float(stats.skew(arr))
        kurt = float(stats.kurtosis(arr))  # excess kurtosis (normal = 0)

        # Max and min in standard deviations
        z_max = (arr.max() - mean) / std_dev
        z_min = (arr.min() - mean) / std_dev

        # Probability under normal distribution
        prob_z_min = float(stats.norm.cdf(z_min))
        prob_z_max = float(1 - stats.norm.cdf(z_max))

        # Count outliers beyond 3 standard deviations
        upper_3sd = mean + 3 * std_dev
        lower_3sd = mean - 3 * std_dev
        n_outliers = int(np.sum((arr < lower_3sd) | (arr > upper_3sd)))
        expected_outliers = round(n * 0.003)

        is_normal = p_value > 0.05

        if is_normal:
            verdict = (
                "The data does NOT reject normality. This is somewhat unusual for daily returns. "
                "Either the sample is small, or this asset genuinely has tamer return dynamics."
            )
        else:
            verdict = (
                "The data REJECTS normality (p < 0.05). This is typical for financial returns. "
                "The normal distribution is not a safe model for this asset's risk."
            )

        return {
            "asset_name": asset_name,
            "n_observations": n,
            "mean_return_pct": round(mean * 100, 6),
            "std_dev_pct": round(std_dev * 100, 6),
            "dagostino_pearson_statistic": round(float(statistic), 4),
            "dagostino_pearson_pvalue": float(p_value),
            "jarque_bera_pvalue": float(jb_pvalue),
            "is_normally_distributed": is_normal,
            "skewness": round(skewness, 4),
            "excess_kurtosis": round(kurt, 4),
            "max_return_in_std_devs": round(z_max, 3),
            "min_return_in_std_devs": round(z_min, 3),
            "probability_max_under_normal": round(prob_z_max, 20),
            "probability_min_under_normal": round(prob_z_min, 20),
            "actual_outliers_beyond_3sd": n_outliers,
            "expected_outliers_if_normal": expected_outliers,
            "verdict": verdict,
            "plain_english": (
                f"Normality test for {asset_name} ({n} observations). "
                f"Result: {'NOT NORMAL' if not is_normal else 'POSSIBLY NORMAL'}. "
                f"P-value: {p_value:.2e} ({'reject' if not is_normal else 'cannot reject'} normality at 5% significance). "
                f"Excess kurtosis: {kurt:.2f} (normal = 0; positive = fat tails). "
                f"Skewness: {skewness:.4f} (normal = 0; negative = more crashes than rallies). "
                f"Extreme events check: the biggest single-day gain was {z_max:.1f} standard deviations above average. "
                f"In a normal distribution, this should happen with probability {prob_z_max:.2e}. "
                f"The biggest single-day loss was {abs(z_min):.1f} standard deviations below average. "
                f"Outliers beyond 3 standard deviations: {n_outliers} actual vs {expected_outliers} expected under normality. "
                f"You have {n_outliers}x more extreme events than a normal distribution predicts. "
                f"{verdict}"
            )
        }

    @staticmethod
    def fit_student_t_distribution(
        returns: List[float],
        asset_name: str = "Asset"
    ) -> Dict[str, Any]:
        """
        Fit a Student's t-distribution to daily returns using Maximum Likelihood Estimation.

        Since we know stock returns have fat tails (more extreme events than normal),
        the Student's t-distribution is a better model. It is like the normal distribution
        but with a parameter called 'degrees of freedom' (df) that controls tail thickness.

        Low df (e.g., 3-5): Very fat tails. Extreme events are common.
        High df (e.g., 30+): Approaches the normal distribution. Tails thin out.

        Real S&P 500 data typically fits a t-distribution with df between 3 and 6.
        This means market crashes are many times more likely than a normal model suggests.
        This is why many banks were blindsided in 2008 - their models assumed normality.
        """
        arr = np.array(returns)
        if len(arr) < 30:
            return {"error": "Need at least 30 observations for reliable t-distribution fitting."}

        # Fit via MLE
        df, loc, scale = stats.t.fit(arr)

        # Compare fit quality: KS test against normal and t
        ks_vs_normal = stats.kstest(arr, 'norm', args=(np.mean(arr), np.std(arr, ddof=1)))
        ks_vs_t = stats.kstest(arr, 't', args=(df, loc, scale))

        # Generate 5th and 95th percentiles from both distributions
        p5_normal = float(stats.norm.ppf(0.05, loc=np.mean(arr), scale=np.std(arr, ddof=1)))
        p5_t = float(stats.t.ppf(0.05, df=df, loc=loc, scale=scale))
        p95_normal = float(stats.norm.ppf(0.95, loc=np.mean(arr), scale=np.std(arr, ddof=1)))
        p95_t = float(stats.t.ppf(0.95, df=df, loc=loc, scale=scale))

        if df < 4:
            tail_description = "Extremely fat tails. Market crashes are very frequent by statistical standards."
        elif df < 6:
            tail_description = "Fat tails. Extreme events happen much more often than a normal model predicts."
        elif df < 10:
            tail_description = "Moderately fat tails. The normal model still underestimates crash risk."
        else:
            tail_description = "Tails approaching normality. The asset behaves more predictably."

        return {
            "asset_name": asset_name,
            "t_distribution_degrees_of_freedom": round(df, 4),
            "t_distribution_location": round(loc, 8),
            "t_distribution_scale": round(scale, 8),
            "tail_description": tail_description,
            "ks_stat_vs_normal": round(float(ks_vs_normal.statistic), 6),
            "ks_stat_vs_t": round(float(ks_vs_t.statistic), 6),
            "t_distribution_fits_better": float(ks_vs_t.statistic) < float(ks_vs_normal.statistic),
            "5th_percentile_normal_pct": round(p5_normal * 100, 4),
            "5th_percentile_t_pct": round(p5_t * 100, 4),
            "95th_percentile_normal_pct": round(p95_normal * 100, 4),
            "95th_percentile_t_pct": round(p95_t * 100, 4),
            "plain_english": (
                f"Student's t-distribution fit for {asset_name}. "
                f"Degrees of freedom: {df:.2f}. {tail_description} "
                f"The t-distribution fits the data {'BETTER' if ks_vs_t.statistic < ks_vs_normal.statistic else 'similarly'} "
                f"than the normal distribution (KS stat: {ks_vs_t.statistic:.4f} vs {ks_vs_normal.statistic:.4f}). "
                f"Bad day estimate (5th percentile): Normal model says -{abs(p5_normal)*100:.2f}%, "
                f"t-distribution says -{abs(p5_t)*100:.2f}%. "
                f"The t-distribution predicts a {abs(abs(p5_t)-abs(p5_normal))*100:.2f}% worse bad day "
                f"than the normal model. If you are using Value at Risk (VaR) with a normal assumption, "
                f"you are almost certainly underestimating your downside risk."
            )
        }


# ============================================================================
# LESSON 3: SPECIAL MATRICES FOR EQUITY ANALYSIS
# ============================================================================

class SpecialMatrixAnalyser:
    """
    Matrices are how quantitative finance actually works under the hood.

    When you hear 'portfolio optimization' or 'risk model' or 'Monte Carlo
    simulation', the code behind it is almost always built on one of the
    special matrices covered here.

    - Symmetric matrices: covariance and correlation matrices are symmetric.
      This makes them much faster to compute and store.
    - Positive definite matrices: guarantee that risk is always positive
      (you cannot have negative variance) and that math operations are stable.
    - Cholesky factorization: the key algorithm for generating realistic
      simulated stock returns that respect the correlations between stocks.
    """

    @staticmethod
    def verify_symmetric(matrix: List[List[float]], name: str = "Matrix") -> Dict[str, Any]:
        """
        Check if a matrix is symmetric (equal to its transpose).

        In finance, covariance and correlation matrices are ALWAYS symmetric
        because Cov(A, B) = Cov(B, A). The correlation of Apple to Ford
        is the same as the correlation of Ford to Apple. There is no 'direction'.

        This matters because a symmetric matrix can be diagonalized, which
        means we can break it into simpler parts. Diagonalization is the
        mathematical foundation for PCA, factor models, and risk decomposition.
        """
        A = np.array(matrix)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            return {"error": "Matrix must be square (same number of rows and columns)."}

        n = A.shape[0]
        is_symmetric = bool(np.allclose(A, A.T))
        max_asymmetry = float(np.max(np.abs(A - A.T)))

        # Diagonalization attempt
        eigenvalues, eigenvectors = np.linalg.eig(A)
        eigenvalues = eigenvalues.real
        eigenvectors = eigenvectors.real
        all_real_eigenvalues = bool(np.allclose(np.linalg.eig(A)[0].imag, 0))

        return {
            "matrix_name": name,
            "size": f"{n}x{n}",
            "is_symmetric": is_symmetric,
            "max_deviation_from_symmetry": round(max_asymmetry, 10),
            "all_eigenvalues_are_real": all_real_eigenvalues,
            "eigenvalues": [round(float(e), 6) for e in eigenvalues],
            "n_non_zero_eigenvalues": int(np.sum(np.abs(eigenvalues) > 1e-10)),
            "plain_english": (
                f"{name} symmetry check: {'SYMMETRIC' if is_symmetric else 'NOT SYMMETRIC'}. "
                f"Size: {n}x{n}. "
                + (
                    "Covariance and correlation matrices are always symmetric because "
                    "the relationship between any two assets is the same in both directions. "
                    if is_symmetric else
                    f"Largest asymmetry: {max_asymmetry:.2e}. "
                    "This matrix may have numerical precision issues, or it was constructed incorrectly. "
                    "For financial use (as a covariance matrix), it should be perfectly symmetric. "
                )
                + f"Eigenvalues: {[round(float(e),4) for e in eigenvalues]}. "
                f"Number of non-zero eigenvalues (rank): {int(np.sum(np.abs(eigenvalues) > 1e-10))}."
            )
        }

    @staticmethod
    def check_positive_definite(matrix: List[List[float]], name: str = "Matrix") -> Dict[str, Any]:
        """
        Check if a matrix is positive definite or positive semidefinite.

        A correlation or covariance matrix MUST be positive semidefinite.
        Here is why: variance is always positive. The covariance matrix
        encodes all variances and co-variances. If any combination of
        portfolio weights produced a negative variance, it would mean a portfolio
        exists with guaranteed zero risk - which violates financial reality.

        Positive definite (all eigenvalues > 0) = can be inverted, can be
        used in optimization without numerical problems.

        Positive semidefinite (all eigenvalues >= 0) = covariance is
        non-negative for all portfolios, but the matrix may not be invertible.
        """
        A = np.array(matrix)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            return {"error": "Matrix must be square."}

        eigenvalues = np.linalg.eigvals(A).real
        determinant = float(np.linalg.det(A))
        rank = int(np.linalg.matrix_rank(A))
        n = A.shape[0]

        is_pd = bool(np.all(eigenvalues > 0))
        is_psd = bool(np.all(eigenvalues >= -1e-10))
        min_eigenvalue = float(np.min(eigenvalues))
        max_eigenvalue = float(np.max(eigenvalues))
        condition_number = float(max_eigenvalue / min_eigenvalue) if min_eigenvalue != 0 else float('inf')

        if is_pd:
            status = "POSITIVE DEFINITE"
            financial_meaning = (
                "The matrix is well-behaved. All portfolio variances are positive. "
                "It can be safely inverted for portfolio optimization. "
                "Cholesky factorization will work. Monte Carlo simulation is ready."
            )
        elif is_psd:
            status = "POSITIVE SEMIDEFINITE"
            financial_meaning = (
                "The matrix has zero eigenvalues. Some portfolio combinations have zero variance. "
                "This usually means assets are perfectly correlated or the dataset has fewer observations "
                "than assets. Cannot be inverted directly. Portfolio optimization may have numerical issues."
            )
        else:
            status = "INDEFINITE (problematic)"
            financial_meaning = (
                "The matrix has negative eigenvalues. This should NEVER happen for a real covariance matrix. "
                "Likely causes: data corruption, floating-point errors, or mathematical errors. "
                "Do not use this matrix for portfolio optimization."
            )

        return {
            "matrix_name": name,
            "status": status,
            "is_positive_definite": is_pd,
            "is_positive_semidefinite": is_psd,
            "determinant": round(determinant, 10),
            "rank": rank,
            "full_rank": rank == n,
            "min_eigenvalue": round(min_eigenvalue, 8),
            "max_eigenvalue": round(max_eigenvalue, 8),
            "condition_number": round(condition_number, 4) if not math.isinf(condition_number) else "infinite",
            "all_eigenvalues": [round(float(e), 6) for e in eigenvalues],
            "financial_meaning": financial_meaning,
            "plain_english": (
                f"{name}: {status}. "
                f"Eigenvalue range: [{min_eigenvalue:.6f}, {max_eigenvalue:.6f}]. "
                f"Determinant: {determinant:.6f}. Rank: {rank} (full rank: {rank==n}). "
                f"{financial_meaning}"
            )
        }

    @staticmethod
    def cholesky_factorization(
        correlation_or_covariance_matrix: List[List[float]],
        name: str = "Matrix"
    ) -> Dict[str, Any]:
        """
        Cholesky factorization decomposes a positive definite matrix S into S = L * L^T.

        L is a lower triangular matrix. Think of it as the 'square root' of
        the covariance matrix.

        Why does this matter for finance?

        When you want to simulate 1,000 possible future days of stock returns,
        you need the simulated returns to be correlated correctly. Apple and NASDAQ
        should move together; Ford and Apple should be less correlated.

        The process:
        1. Take the real correlation matrix from historical data.
        2. Compute L via Cholesky factorization.
        3. Generate independent random returns (no correlation, all separate).
        4. Multiply by L. The result: correlated random returns that respect
           the real-world relationships between the stocks.

        This is how every major investment bank generates their risk scenarios.
        """
        A = np.array(correlation_or_covariance_matrix)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            return {"error": "Matrix must be square."}

        # Check positive definite first
        eigenvalues = np.linalg.eigvals(A).real
        if not np.all(eigenvalues > 0):
            return {
                "error": "Matrix is not positive definite. Cholesky factorization requires all eigenvalues > 0.",
                "min_eigenvalue": round(float(np.min(eigenvalues)), 8),
                "suggestion": "Add a small regularization term to the diagonal (e.g., 1e-6 * I) to make it positive definite."
            }

        try:
            L = np.linalg.cholesky(A)
            # Verify: L @ L.T should equal original
            reconstruction = L @ L.T
            max_error = float(np.max(np.abs(reconstruction - A)))

            return {
                "matrix_name": name,
                "size": f"{A.shape[0]}x{A.shape[0]}",
                "cholesky_factor_L": [[round(float(L[i, j]), 8) for j in range(L.shape[1])] for i in range(L.shape[0])],
                "max_reconstruction_error": round(max_error, 12),
                "reconstruction_accurate": max_error < 1e-8,
                "plain_english": (
                    f"Cholesky factorization of {name} ({A.shape[0]}x{A.shape[0]}) successful. "
                    f"The lower triangular factor L was computed. Reconstruction error: {max_error:.2e} "
                    f"(effectively zero, confirming L @ L^T = original matrix). "
                    f"This L matrix is now ready for Monte Carlo simulation. "
                    f"Multiply L by a vector of independent random returns to get "
                    f"correlated simulated returns that match your historical correlation structure."
                )
            }
        except np.linalg.LinAlgError as e:
            return {"error": f"Cholesky factorization failed: {str(e)}"}

    @staticmethod
    def monte_carlo_correlated_returns(
        correlation_matrix: List[List[float]],
        asset_names: List[str],
        n_simulations: int = 1000,
        daily_means: Optional[List[float]] = None,
        daily_stds: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Generate n_simulations days of correlated stock returns using Cholesky.

        This is the real-life application of Cholesky factorization.
        Banks use this to ask: 'What could our portfolio look like in 1,000
        different possible futures?' The answer tells them how much capital
        to hold in reserve.

        The three steps:
        1. L = Cholesky factor of the correlation matrix
        2. Z = n independent standard normal random variables (one per asset)
        3. X = mean + std * (L @ Z) = correlated returns with correct mean and volatility

        The output correlation of the simulated returns should match the
        input correlation matrix (within sampling error).
        """
        C = np.array(correlation_matrix)
        n_assets = C.shape[0]

        if len(asset_names) != n_assets:
            return {"error": f"Need {n_assets} asset names, got {len(asset_names)}."}

        # Default mean and std
        means = np.array(daily_means) if daily_means else np.zeros(n_assets)
        stds = np.array(daily_stds) if daily_stds else np.ones(n_assets) * 0.01

        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return {"error": "Correlation matrix is not positive definite. Cannot perform Cholesky."}

        np.random.seed(42)
        Z = np.random.standard_normal((n_assets, n_simulations))
        correlated_Z = L @ Z    # shape: (n_assets, n_simulations)

        # Scale to actual means and stds
        simulated_returns = means[:, np.newaxis] + stds[:, np.newaxis] * correlated_Z

        # Compute sample correlation of simulated returns
        sample_corr = np.corrcoef(simulated_returns)

        # Compare to input correlation
        corr_error = float(np.max(np.abs(sample_corr - C)))

        # Summary stats per asset
        asset_summaries = {}
        for i, name in enumerate(asset_names):
            r = simulated_returns[i]
            asset_summaries[name] = {
                "simulated_mean_pct": round(float(np.mean(r)) * 100, 4),
                "simulated_std_pct": round(float(np.std(r)) * 100, 4),
                "worst_simulated_day_pct": round(float(np.min(r)) * 100, 4),
                "best_simulated_day_pct": round(float(np.max(r)) * 100, 4),
                "pct_negative_days": round(float(np.mean(r < 0)) * 100, 2)
            }

        # Simulated correlation matrix
        sim_corr_dict = {}
        for i, a in enumerate(asset_names):
            sim_corr_dict[a] = {asset_names[j]: round(float(sample_corr[i, j]), 4) for j in range(n_assets)}

        return {
            "n_simulations": n_simulations,
            "n_assets": n_assets,
            "asset_names": asset_names,
            "input_correlation_preserved": corr_error < 0.05,
            "max_correlation_error": round(corr_error, 6),
            "simulated_correlation_matrix": sim_corr_dict,
            "asset_simulation_summaries": asset_summaries,
            "plain_english": (
                f"Monte Carlo simulation: {n_simulations} simulated trading days for {n_assets} assets "
                f"({', '.join(asset_names)}). "
                f"The simulation preserves historical correlations: max error = {corr_error:.4f} "
                f"({'excellent' if corr_error < 0.02 else 'good' if corr_error < 0.05 else 'acceptable'}). "
                f"This means the simulated returns respect the real-world relationships between the assets. "
                f"When Apple falls in the simulation, Ford and Walmart also tend to fall, in proportion "
                f"to their historical correlations. "
                f"These {n_simulations} scenarios can be used to estimate portfolio risk, "
                f"stress-test positions, or determine how much capital to hold in reserve."
            )
        }

    @staticmethod
    def covariance_to_correlation_conversion(
        covariance_matrix: List[List[float]],
        asset_names: List[str]
    ) -> Dict[str, Any]:
        """
        Convert a covariance matrix to a correlation matrix and back.

        Formula: Corr(X, Y) = Cov(X, Y) / (std_dev(X) * std_dev(Y))

        The diagonal of the covariance matrix contains variances.
        Taking the square root gives standard deviations.
        Dividing each element by the product of the two relevant
        standard deviations gives the correlation.

        This conversion is useful because:
        - Covariance is harder to interpret (units are % squared)
        - Correlation is instantly interpretable (always -1 to +1)
        - Cholesky factorization is easier on the correlation matrix
        """
        S = np.array(covariance_matrix)
        n = len(asset_names)

        if S.shape != (n, n):
            return {"error": f"Matrix shape {S.shape} does not match {n} asset names."}

        # Standard deviations from diagonal
        std_devs = np.sqrt(np.diag(S))

        # Correlation matrix
        D = np.outer(std_devs, std_devs)
        C = S / D

        cov_dict = {}
        corr_dict = {}
        for i, a in enumerate(asset_names):
            cov_dict[a] = {asset_names[j]: round(float(S[i, j]), 8) for j in range(n)}
            corr_dict[a] = {asset_names[j]: round(float(C[i, j]), 6) for j in range(n)}

        return {
            "asset_names": asset_names,
            "std_devs_daily_pct": {asset_names[i]: round(float(std_devs[i]) * 100, 6) for i in range(n)},
            "covariance_matrix": cov_dict,
            "correlation_matrix": corr_dict,
            "plain_english": (
                f"Converted {n}x{n} covariance matrix to correlation matrix. "
                f"Daily standard deviations: {', '.join(f'{asset_names[i]}={std_devs[i]*100:.3f}%' for i in range(n))}. "
                f"The covariance matrix is hard to read because the scale depends on the unit of returns. "
                f"The correlation matrix always ranges from -1 to +1, making it easy to compare "
                f"across different assets or time periods."
            )
        }