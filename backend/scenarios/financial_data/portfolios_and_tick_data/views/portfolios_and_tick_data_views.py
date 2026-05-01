"""
portfolios_and_tick_data_views.py
Financial Data — Module 3: Working with Portfolios and Tick Data
12 Django REST Framework views, each returning charts (base64 PNG), computed metrics, and deep insights.

Lesson 1: Portfolio Returns and Variance (4 endpoints)
Lesson 2: VaR / CVaR / Sharpe (4 endpoints)
Lesson 3: Tick Data Pipeline (4 endpoints)
"""

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
import traceback
import numpy as np
import pandas as pd
import glob
from django.conf import settings

from .portfolios_and_tick_data_calcs import (
    # Lesson 1
    compute_all_returns,
    compute_portfolio_returns,
    geometric_vs_arithmetic_demo,
    build_efficient_frontier,
    simulate_correlation_variance_impact,
    chart_return_types,
    chart_geometric_vs_arithmetic,
    chart_portfolio_risk_return,
    chart_correlation_variance_impact,
    chart_efficient_frontier,
    # Lesson 2
    compute_adjusted_close,
    compute_total_and_excess_returns,
    compute_sharpe_ratio,
    compute_var_cvar_all_methods,
    chart_var_full_dashboard,
    # Lesson 3
    load_btc_kraken,
    load_rvn_binance,
    load_l1_aglj,
    clean_btc_splits,
    clean_l1_data,
    compute_tick_statistics,
    compute_order_flow_imbalance,
    compute_l1_ofi,
    resample_to_ohlcv,
    compute_intraday_realised_volatility,
    chart_tick_data_overview,
    chart_tick_cleaning_comparison,
    chart_ofi_vs_price,
    chart_ohlcv_from_ticks,
)


# ════════════════════════════════════════════════════════════════════════════
# LESSON 1 — Portfolio Returns and Variance
# ════════════════════════════════════════════════════════════════════════════

class ReturnTypesAnalysisView(APIView):
    """
    POST: {"asset": "TSLA", "csv_path": "/path/to/TSLA_stock_price.csv"}
    
    Analyzes percent returns vs log returns, geometric vs arithmetic mean,
    and cumulative wealth paths. Deep explanation of Jensen's inequality,
    when to use each type, annualisation formulas.
    """
    def post(self, request):
        try:
            asset = request.data.get("asset", "TSLA")
            csv_path = request.data.get("csv_path")
            
            if not csv_path:
                # Auto-discover
                pattern = f"*{asset}*.csv"
                found = glob.glob(pattern)
                if found:
                    csv_path = found[0]
                else:
                    return Response({"error": f"No CSV found for {asset}"}, 
                                  status=status.HTTP_400_BAD_REQUEST)
            
            prices = pd.read_csv(csv_path, index_col=0, parse_dates=True)[asset]
            prices = pd.DataFrame({asset: prices})
            
            ret = compute_all_returns(prices)
            chart_b64 = chart_return_types(prices, asset)
            
            insights = {
                "daily_pct_mean": round(float(ret["geom_mean"]) * 100, 4),
                "daily_log_mean": round(float(ret["arith_mean"]) * 100, 4),
                "jensen_adjustment": round(float(ret["arith_mean"] - ret["geom_mean"]) * 100, 6),
                "annual_pct_return": round(float(ret["annual_pct"]) * 100, 3),
                "annual_log_return": round(float(ret["annual_log"]) * 100, 3),
                "annual_effective": round(float(ret["annual_eff"]) * 100, 3),
                "total_cumulative_pct": round(float(ret["cumulative"]) * 100, 2),
                "total_cumulative_log": round(float(ret["cum_log"]) * 100, 2),
            }
            
            explanation = (
                f"**Geometric Mean**: {insights['daily_pct_mean']:.4f}% daily. "
                f"This is the actual compound growth rate. Use this for performance reporting. "
                f"Annualised: {insights['annual_pct_return']:.2f}%. "
                f"\n\n"
                f"**Arithmetic Mean (Log Returns)**: {insights['daily_log_mean']:.4f}% daily. "
                f"This is the expected return for statistical models, optimisation, and risk models. "
                f"Annualised additively: {insights['annual_log_return']:.2f}%. "
                f"\n\n"
                f"**Jensen's Inequality Gap**: {insights['jensen_adjustment']:.6f}% daily. "
                f"The arithmetic mean always exceeds geometric mean by approximately σ²/2. "
                f"This gap is why you cannot mix return types in formulas—use consistent type throughout. "
                f"\n\n"
                f"**Verification**: (1 + geom)^252 = e^(arith×252) should hold. "
                f"Annual pct = {insights['annual_pct_return']:.2f}%, Annual eff = {insights['annual_effective']:.2f}%. "
                f"If these differ, recalculate. "
                f"\n\n"
                f"**Total Period**: {insights['total_cumulative_pct']:.2f}% via pct returns, "
                f"{insights['total_cumulative_log']:.2f}% via log. These should be nearly identical."
            )
            
            return Response({
                "asset": asset,
                "insights": insights,
                "explanation": explanation,
                "chart_b64": chart_b64,
            })
        except Exception as e:
            return Response({"error": str(e), "traceback": traceback.format_exc()},
                          status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class GeometricVsArithmeticView(APIView):
    """
    POST: {"period_returns": [0.20, -0.18, 0.15, -0.10]}
    
    Worked example from Lesson 1 §3.1: demonstrates why arithmetic mean
    deceives when compounding, and geometric mean correctly predicts end value.
    """
    def post(self, request):
        try:
            period_returns = request.data.get("period_returns", [0.20, -0.18])
            start_value = request.data.get("start_value", 100.0)
            
            result = geometric_vs_arithmetic_demo(start_value, period_returns)
            chart_b64 = chart_geometric_vs_arithmetic(result)
            
            explanation = (
                f"**Setup**: Invest ${start_value:,.0f} for {len(period_returns)} periods. "
                f"Period returns: {[f'{r:+.1%}' for r in period_returns]}. "
                f"\n\n"
                f"**Arithmetic Path** (WRONG for compounding): Assumes the same average return "
                f"{result['arithmetic_mean']:+.2%} each period. "
                f"Ends at ${result['arithmetic_final']:.2f}. "
                f"This overestimates actual growth because it ignores volatility drag. "
                f"\n\n"
                f"**Actual Path** (Reality): Apply each period's return sequentially. "
                f"Ends at ${result['actual_final']:.2f}. "
                f"This is the true compounded result. "
                f"\n\n"
                f"**Geometric Path** (CORRECT): Use geometric mean {result['geometric_mean']:+.2%} each period. "
                f"Ends at ${result['geometric_final']:.2f}. "
                f"This matches the actual path perfectly—it's the 'fair' constant return that replicates actual compounding. "
                f"\n\n"
                f"**Error from Arithmetic**: ${result['error_from_arithmetic']:+.2f}. "
                f"For longer periods or higher volatility, this error explodes. "
                f"\n\n"
                f"**Rule of Thumb**: Use geometric mean for historical analysis (what actually happened). "
                f"Use arithmetic mean for forward-looking risk models (what might happen next)."
            )
            
            return Response({
                "period_returns": period_returns,
                "start_value": start_value,
                "result": result,
                "explanation": explanation,
                "chart_b64": chart_b64,
            })
        except Exception as e:
            return Response({"error": str(e), "traceback": traceback.format_exc()},
                          status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class PortfolioRiskReturnView(APIView):
    """
    POST: {
      "csv_paths": {"ASSET1": "/path/to/csv1", "ASSET2": "/path/to/csv2", ...},
      "weights": [0.4, 0.3, 0.3]
    }
    
    Full portfolio analysis: correlation matrix, portfolio variance via w^T Σ w,
    marginal contribution of each asset, diversification benefit.
    """
    def post(self, request):
        try:
            csv_paths = request.data.get("csv_paths", {})
            weights = request.data.get("weights")
            
            if not csv_paths or not weights:
                return Response({"error": "Require csv_paths dict and weights array"},
                              status=status.HTTP_400_BAD_REQUEST)
            
            # Load prices
            prices = {}
            for asset, path in csv_paths.items():
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                prices[asset] = df.iloc[:, 0]
            
            prices_df = pd.DataFrame(prices)
            
            port_result = compute_portfolio_returns(prices_df, weights)
            chart_b64 = chart_portfolio_risk_return(port_result)
            
            assets = port_result["assets"]
            cov_mat = port_result["cov_mat"]
            
            # Diversification benefit
            weighted_indiv_std = sum(w * port_result["asset_stds"][a] 
                                     for w, a in zip(weights, assets))
            diversification_benefit = weighted_indiv_std - port_result["port_std"]
            
            explanation = (
                f"**Portfolio Composition**: {', '.join([f'{a}: {w:.1%}' for a, w in zip(assets, weights)])}. "
                f"\n\n"
                f"**Portfolio Volatility**: {port_result['port_std']*100:.2f}% daily. "
                f"This is σ_p = √(w^T Σ w), where Σ is the covariance matrix. "
                f"The covariance matrix Σ = D R D where D = diag(σ_i) and R = correlation matrix. "
                f"\n\n"
                f"**Diversification Benefit**: {diversification_benefit*100:.2f}%. "
                f"Weighted average of individual volatilities = {weighted_indiv_std*100:.2f}%. "
                f"Portfolio volatility = {port_result['port_std']*100:.2f}%. "
                f"The difference is the power of negative correlation—assets move differently, reducing total risk. "
                f"\n\n"
                f"**Marginal Contribution to Variance (MCV)**: ∂(σ²_p)/∂(w_i) = 2·(Σ·w)_i. "
                f"Assets with high MCV contribute disproportionately to portfolio risk. "
                f"Reduce their weight or replace with negatively correlated assets. "
                f"\n\n"
                f"**Annualised Portfolio Return**: {port_result['port_annual_pct']*100:.2f}% "
                f"(using geometric mean, correct for performance reporting). "
                f"Annualised portfolio volatility: {port_result['port_std']*np.sqrt(252)*100:.2f}%. "
                f"\n\n"
                f"**Lesson 1 §6.2 Proof**: The partial derivative d(σ²_p)/d(ρ_ij) = w_i·w_j·σ_i·σ_j > 0. "
                f"This proves mathematically that higher correlation ALWAYS increases portfolio variance, all else equal."
            )
            
            return Response({
                "assets": assets,
                "weights": {a: round(w, 4) for a, w in zip(assets, weights)},
                "portfolio_std_daily_pct": round(port_result["port_std"] * 100, 4),
                "portfolio_annual_std_pct": round(port_result["port_std"] * np.sqrt(252) * 100, 2),
                "portfolio_annual_return_pct": round(port_result["port_annual_pct"] * 100, 3),
                "diversification_benefit_pct": round(diversification_benefit * 100, 2),
                "marginal_contrib_to_var": {k: round(v, 8) for k, v in port_result["marginal_contrib_to_var"].items()},
                "correlation_matrix": cov_mat.corr().round(3).to_dict(),
                "explanation": explanation,
                "chart_b64": chart_b64,
            })
        except Exception as e:
            return Response({"error": str(e), "traceback": traceback.format_exc()},
                          status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class EfficientFrontierView(APIView):
    """
    POST: {
      "csv_paths": {"ASSET1": "...", "ASSET2": "...", ...},
      "risk_free_rate": 0.04
    }
    
    Lesson 1 §7 + Lesson 2 §3-4: builds 20,000-portfolio cloud via Dirichlet sampling,
    computes tangency portfolio (max Sharpe), min-variance portfolio, efficient frontier curve,
    and Capital Market Line. Deep explanation of Sharpe ratio, CML, and optimal portfolio choice.
    """
    def post(self, request):
        try:
            csv_paths = request.data.get("csv_paths", {})
            risk_free_rate = request.data.get("risk_free_rate", 0.04)
            
            if not csv_paths:
                return Response({"error": "Require csv_paths dict"},
                              status=status.HTTP_400_BAD_REQUEST)
            
            # Load prices
            prices = {}
            for asset, path in csv_paths.items():
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                prices[asset] = df.iloc[:, 0]
            
            prices_df = pd.DataFrame(prices)
            pct_returns = prices_df.pct_change().dropna()
            
            eff = build_efficient_frontier(pct_returns, risk_free_rate)
            chart_b64 = chart_efficient_frontier(eff)
            
            explanation = (
                f"**Efficient Frontier Construction** (Lesson 1 §7, Lesson 2 §3-4): "
                f"\n\n"
                f"1. **Monte-Carlo Cloud** ({len(eff['mc_df']):,} portfolios): "
                f"Sample random weights using Dirichlet distribution. Each dot = one possible portfolio. "
                f"Colour = Sharpe ratio (higher = better risk-adjusted return). "
                f"\n\n"
                f"2. **Tangency Portfolio** (max Sharpe ratio): "
                f"Weights: {', '.join([f'{a}: {w:.2%}' for a, w in eff['tangency_weights'].items()])}. "
                f"Expected return: {eff['tangency_ret']:.2f}%, Volatility: {eff['tangency_std']:.2f}%, "
                f"Sharpe ratio: {eff['tangency_sharpe']:.4f}. "
                f"This is the ONLY risky portfolio you should own if lending/borrowing at risk-free rate is available. "
                f"\n\n"
                f"3. **Minimum Variance Portfolio**: "
                f"Weights: {', '.join([f'{a}: {w:.2%}' for a, w in eff['minvar_weights'].items()])}. "
                f"Return: {eff['minvar_ret']:.2f}%, Volatility: {eff['minvar_std']:.2f}%. "
                f"Lowest possible portfolio standard deviation. Some investors prefer this for extreme risk aversion. "
                f"\n\n"
                f"4. **Efficient Frontier Curve** (green): "
                f"Locus of portfolios offering maximum return for each level of risk. "
                f"Any portfolio NOT on this curve is suboptimal—you can always do better. "
                f"Constructed via Lagrangian optimisation at {len(eff['frontier_rets'])} target return levels. "
                f"\n\n"
                f"5. **Capital Market Line** (yellow dashed): "
                f"Straight line from risk-free asset ({risk_free_rate*100:.1f}%) through tangency portfolio. "
                f"ANY point on CML is achieved by mixing risk-free lending/borrowing with tangency portfolio. "
                f"Slope = Sharpe ratio = {eff['tangency_sharpe']:.4f}. "
                f"This is Lesson 2 §4: in equilibrium, ALL investors should own the same risky portfolio (tangency). "
                f"\n\n"
                f"**Key Insight**: If you can borrow/lend at risk-free rate, "
                f"owning anything other than tangency portfolio + cash/debt is a mistake. "
                f"The efficient frontier becomes a single straight line (CML), not a curve. "
            )
            
            return Response({
                "assets": eff["assets"],
                "risk_free_rate_pct": risk_free_rate * 100,
                "tangency": {
                    "weights": eff["tangency_weights"],
                    "expected_return_pct": eff["tangency_ret"],
                    "volatility_pct": eff["tangency_std"],
                    "sharpe_ratio": eff["tangency_sharpe"],
                },
                "min_variance": {
                    "weights": eff["minvar_weights"],
                    "expected_return_pct": eff["minvar_ret"],
                    "volatility_pct": eff["minvar_std"],
                },
                "frontier_points": len(eff["frontier_rets"]),
                "monte_carlo_portfolios": len(eff["mc_df"]),
                "explanation": explanation,
                "chart_b64": chart_b64,
            })
        except Exception as e:
            return Response({"error": str(e), "traceback": traceback.format_exc()},
                          status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ════════════════════════════════════════════════════════════════════════════
# LESSON 2 — Sharpe Ratio, Adjusted Returns, VaR / CVaR
# ════════════════════════════════════════════════════════════════════════════

class SharpeRatioView(APIView):
    """
    POST: {
      "csv_path": "/path/to/returns.csv",
      "asset": "ASSET_NAME",
      "risk_free_annual": 0.04
    }
    
    Annualised Sharpe ratio, Sortino ratio, excess return analysis.
    Deep explanation of what Sharpe means, why volatility is the denominator,
    and when Sortino is preferable.
    """
    def post(self, request):
        try:
            csv_path = request.data.get("csv_path")
            asset = request.data.get("asset")
            risk_free_annual = request.data.get("risk_free_annual", 0.04)
            
            df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            if asset:
                returns = df[asset].pct_change().dropna()
            else:
                returns = df.iloc[:, 0].pct_change().dropna()
            
            result = compute_sharpe_ratio(returns, risk_free_annual)
            
            explanation = (
                f"**Sharpe Ratio**: {result['sharpe_ratio']:.4f}. "
                f"This is the risk-adjusted return: (E[r] - rf) / σ × √252. "
                f"\n\n"
                f"**Interpretation**: For every unit of volatility you bear, you earn {result['sharpe_ratio']:.4f} "
                f"units of excess return (above risk-free rate). "
                f"Higher Sharpe = better risk-adjusted performance. "
                f"Benchmark: Sharpe > 1 is good, > 2 is excellent, > 3 is exceptional. "
                f"\n\n"
                f"**Annualised Excess Return**: {result['annualised_return_pct']:.2f}% - {result['risk_free_rate_annual_pct']:.2f}% "
                f"= {result['annualised_return_pct'] - result['risk_free_rate_annual_pct']:.2f}%. "
                f"This is the alpha you're earning above risk-free. "
                f"\n\n"
                f"**Annualised Volatility**: {result['annualised_volatility_pct']:.2f}%. "
                f"This is the standard deviation of daily returns, annualised. "
                f"\n\n"
                f"**Sortino Ratio**: {result['sortino_ratio']:.4f}. "
                f"Same as Sharpe, but uses ONLY downside volatility (returns below risk-free rate). "
                f"Sortino > Sharpe means upside is more volatile than downside. "
                f"Use Sortino if you care specifically about downside risk (conservative investors). "
                f"\n\n"
                f"**Note on Lesson 2 §4**: The tangency portfolio's Sharpe ratio is the maximum achievable. "
                f"If this asset's Sharpe < tangency Sharpe, it shouldn't be in your portfolio at all. "
            )
            
            return Response({
                "asset": asset,
                "sharpe_ratio": result["sharpe_ratio"],
                "sortino_ratio": result["sortino_ratio"],
                "annualised_return_pct": result["annualised_return_pct"],
                "annualised_volatility_pct": result["annualised_volatility_pct"],
                "risk_free_rate_pct": result["risk_free_rate_annual_pct"],
                "n_observations": result["n_trading_days_used"],
                "explanation": explanation,
            })
        except Exception as e:
            return Response({"error": str(e), "traceback": traceback.format_exc()},
                          status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class VaRCVaRView(APIView):
    """
    POST: {
      "csv_path": "/path/to/returns.csv",
      "asset": "ASSET_NAME",
      "investment": 100000.0,
      "confidence_levels": [0.90, 0.95, 0.99]
    }
    
    Lesson 2 §6-8: All four VaR methods (historical, normal, t-dist, Monte Carlo)
    plus CVaR (expected shortfall). Deep dashboard with fat-tail analysis,
    method comparison, dollar impact, Q-Q plot.
    """
    def post(self, request):
        try:
            csv_path = request.data.get("csv_path")
            asset = request.data.get("asset")
            investment = request.data.get("investment", 100000.0)
            confidence_levels = request.data.get("confidence_levels", [0.90, 0.95, 0.99])
            
            df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            if asset:
                returns = df[asset].pct_change().dropna()
            else:
                returns = df.iloc[:, 0].pct_change().dropna()
            
            result = compute_var_cvar_all_methods(returns, investment, confidence_levels)
            chart_b64 = chart_var_full_dashboard(returns, investment, 0.95, asset or "Asset")
            
            explanation = (
                f"**Value at Risk (VaR)** (Lesson 2 §6): "
                f"Maximum loss expected with X% confidence over 1 day. "
                f"'95% VaR = -2.5%' means: 95% of days the loss is ≤ 2.5%, 5% of days it's worse. "
                f"\n\n"
                f"**Four Methods Compared**: "
                f"\n\n"
                f"1. **Historical**: Direct quantile of empirical returns. "
                f"Assumption: past is representative of future. Breaks during regime changes. "
                f"\n\n"
                f"2. **Parametric Normal** (Lesson 2 §7.1): Assume returns ~ N(μ, σ). "
                f"VaR = μ + σ·Z_α. Fast, closed-form, but underestimates tail risk if returns have fat tails. "
                f"Check kurtosis in dashboard—if > 5, Normal is dangerous. "
                f"\n\n"
                f"3. **Parametric t-distribution** (Lesson 2 §7.3): Assume returns ~ t(ν, μ, σ). "
                f"Heavier tails than Normal, especially when DoF is low. "
                f"Applied rescaling: σ·√((ν-2)/ν) to match empirical variance. "
                f"More realistic for crypto, high-frequency, and crisis periods. "
                f"\n\n"
                f"4. **Monte Carlo** (Lesson 2 §8): Simulate 100,000 returns from fitted distribution. "
                f"Sort, extract quantile. Works with any model, including correlated multivariate. "
                f"Computationally intensive but most flexible. "
                f"\n\n"
                f"**Conditional VaR (CVaR) / Expected Shortfall**: "
                f"Average loss GIVEN that loss exceeds VaR. "
                f"For conservative risk management, use CVaR, not VaR. "
                f"VaR can give false confidence—CVaR tells you how bad the bad tail really is. "
                f"\n\n"
                f"**Lesson 2 §7.3 Note on Fat Tails**: "
                f"When kurtosis > 5, the Normal distribution severely underestimates tail risk. "
                f"The t-distribution with fitted DoF is much more accurate. "
                f"In crypto, equities during crises, and intraday data, kurtosis is often > 10. "
            )
            
            return Response({
                "asset": asset,
                "investment": investment,
                "results": result["results"],
                "return_statistics": result["return_statistics"],
                "explanation": explanation,
                "chart_b64": chart_b64,
            })
        except Exception as e:
            return Response({"error": str(e), "traceback": traceback.format_exc()},
                          status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ════════════════════════════════════════════════════════════════════════════
# LESSON 3 — Tick Data
# ════════════════════════════════════════════════════════════════════════════

class TickDataLoadCleanView(APIView):
    """
    POST: {
      "source": "BTC_KRAKEN" | "RVN_BINANCE" | "AGLJ_L1",
      "file_paths": [list of file paths]
    }
    
    Loads raw tick data, applies full cleaning pipeline (split aggregation, negative spread removal),
    computes statistics, and visualizes raw vs cleaned comparison.
    """
    def post(self, request):
        try:
            source = request.data.get("source", "BTC_KRAKEN")
            file_paths = request.data.get("file_paths", [])
            
            if source == "BTC_KRAKEN":
                if not file_paths:
                    return Response({"error": "Require file_paths for BTC"},
                                  status=status.HTTP_400_BAD_REQUEST)
                df_raw = load_btc_kraken(file_paths[0])
                stats_raw = compute_tick_statistics(df_raw, "price", "UNIX_time")
                
                df_clean = clean_btc_splits(df_raw)
                stats_clean = compute_tick_statistics(df_clean, "price", "UNIX_time")
                
                chart_b64 = chart_tick_cleaning_comparison(df_raw)
                
            elif source == "RVN_BINANCE":
                if not file_paths:
                    return Response({"error": "Require file_paths for RVN"},
                                  status=status.HTTP_400_BAD_REQUEST)
                df_raw = load_rvn_binance(file_paths)
                stats_raw = compute_tick_statistics(df_raw, "price", "UNIX_time")
                df_clean = df_raw  # RVN is cleaner; minimal split aggregation
                stats_clean = stats_raw
                chart_b64 = None
                
            elif source == "AGLJ_L1":
                if not file_paths:
                    return Response({"error": "Require file_paths for AGLJ"},
                                  status=status.HTTP_400_BAD_REQUEST)
                df_raw = load_l1_aglj(file_paths[0])
                stats_raw = compute_tick_statistics(df_raw, "Price", "DateTimeL")
                df_clean = clean_l1_data(df_raw)
                stats_clean = compute_tick_statistics(df_clean, "Price", "DateTimeL")
                chart_b64 = None
                
            else:
                return Response({"error": f"Unknown source: {source}"},
                              status=status.HTTP_400_BAD_REQUEST)
            
            explanation = (
                f"**Raw Tick Data**: {stats_raw['total_ticks']:,} ticks. "
                f"{stats_raw['n_split_transactions']} split transactions ({stats_raw['pct_split_transactions']:.2f}% of ticks, "
                f"{stats_raw['pct_volume_in_splits']:.2f}% of volume). "
                f"\n\n"
                f"**After Cleaning**: {stats_clean['total_ticks']:,} ticks. "
                f"Split transactions aggregated via VWAP. "
                f"Median inter-trade interval: {stats_clean['interval_stats']['median_sec']:.4f}s. "
                f"\n\n"
                f"**Return Kurtosis** (raw: {stats_raw['return_distribution']['kurtosis']:.2f}, "
                f"clean: {stats_clean['return_distribution']['kurtosis']:.2f}): "
                f"Normal distribution has kurtosis = 3. Fat tails (kurtosis > 5) are the rule in tick data. "
                f"This is why parametric Normal VaR fails for high-frequency data—use historical or t-dist VaR. "
                f"\n\n"
                f"**Lesson 3 §3 Note**: Raw tick data cannot be analysed directly. "
                f"Split transactions are individual prints from a single large order. "
                f"They must be aggregated (typically via VWAP) to represent true market events. "
                f"Otherwise, statistical properties are distorted (artificially high kurtosis, zero inter-trade intervals). "
            )
            
            return Response({
                "source": source,
                "stats_raw": stats_raw,
                "stats_clean": stats_clean,
                "explanation": explanation,
                "chart_b64": chart_b64,
            })
        except Exception as e:
            return Response({"error": str(e), "traceback": traceback.format_exc()},
                          status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class TickOFIAnalysisView(APIView):
    """
    POST: {
      "source": "RVN_BINANCE" | "AGLJ_L1",
      "file_paths": [...]
    }
    
    Lesson 3 §7: Compute Order Flow Imbalance, correlate with price,
    analyse rolling correlation stability. Deep explanation of
    why OFI doesn't always predict price (microstructure effects).
    """
    def post(self, request):
        try:
            source = request.data.get("source")
            file_paths = request.data.get("file_paths", [])
            
            if source == "RVN_BINANCE":
                df = load_rvn_binance(file_paths)
                ofi_result = compute_order_flow_imbalance(df)
            elif source == "AGLJ_L1":
                df = load_l1_aglj(file_paths[0])
                df = clean_l1_data(df)
                ofi_result = compute_l1_ofi(df)
            else:
                return Response({"error": f"Unknown source: {source}"},
                              status=status.HTTP_400_BAD_REQUEST)
            
            chart_b64 = chart_ofi_vs_price(ofi_result, source)
            
            explanation = (
                f"**Order Flow Imbalance (OFI)** (Lesson 3 §7): "
                f"Cumulative signed volume = Σ(qty × sign of initiator). "
                f"Buy-initiated trade = +qty, Sell-initiated = -qty. "
                f"\n\n"
                f"**Buying Pressure**: {ofi_result['buying_pct']:.1f}% of volume initiated by buyers. "
                f"**Selling Pressure**: {ofi_result['selling_pct']:.1f}%. "
                f"Net: {ofi_result['net_pressure']}. "
                f"\n\n"
                f"**OFI-Price Correlation**: {ofi_result['pearson_corr_ofi_price']:.4f}. "
                f"Expected: positive (more buyers → price rises). "
                f"If negative or weak: market microstructure effects dominate. "
                f"\n\n"
                f"**Microstructure Explanations for Weak Correlation**: "
                f"1. Large sell orders overwhelm small buy orders—quantity ≠ impact. "
                f"2. Market makers absorb large buy orders → sells momentum up → price falls. "
                f"3. OFI-price relationship changes across time scales (second vs minute vs hour). "
                f"4. Information asymmetry: informed traders hide their intentions. "
                f"\n\n"
                f"**Lesson 3 §7 Finding**: This is a key insight. Naive OFI strategies fail because "
                f"volume imbalance is only a crude proxy for information content. "
                f"Professional traders look at other signals: order book depth, toxicity metrics, etc. "
            )
            
            return Response({
                "source": source,
                "buying_pct": ofi_result["buying_pct"],
                "selling_pct": ofi_result["selling_pct"],
                "net_pressure": ofi_result["net_pressure"],
                "pearson_corr_ofi_price": ofi_result["pearson_corr_ofi_price"],
                "explanation": explanation,
                "chart_b64": chart_b64,
            })
        except Exception as e:
            return Response({"error": str(e), "traceback": traceback.format_exc()},
                          status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class TickOHLCVResampleView(APIView):
    """
    POST: {
      "source": "BTC_KRAKEN" | "RVN_BINANCE" | "AGLJ_L1",
      "file_paths": [...],
      "frequency": "1min" | "5min" | "1H" | "1D"
    }
    
    Lesson 3 §5: Resample tick → OHLCV bars, compute realised volatility
    (Parkinson High/Low estimator). Charts candlestick bars, volume, intraday vol.
    """
    def post(self, request):
        try:
            source = request.data.get("source")
            file_paths = request.data.get("file_paths", [])
            freq = request.data.get("frequency", "1min")
            
            if source == "BTC_KRAKEN":
                df = load_btc_kraken(file_paths[0])
                df_clean = clean_btc_splits(df)
                ohlcv = resample_to_ohlcv(df_clean, freq, "price", "volume")
                
            elif source == "RVN_BINANCE":
                df = load_rvn_binance(file_paths)
                ohlcv = resample_to_ohlcv(df, freq, "price", "qty")
                
            elif source == "AGLJ_L1":
                df = load_l1_aglj(file_paths[0])
                df = clean_l1_data(df)
                trades = df[df["Type"] == "Trade"]
                ohlcv = resample_to_ohlcv(trades, freq, "Price", "Volume")
                
            else:
                return Response({"error": f"Unknown source: {source}"},
                              status=status.HTTP_400_BAD_REQUEST)
            
            vol_est = compute_intraday_realised_volatility(ohlcv, "parkinson")
            chart_b64 = chart_ohlcv_from_ticks(ohlcv, vol_est, source)
            
            explanation = (
                f"**OHLCV Aggregation** (Lesson 3 §5): "
                f"Raw {len(ohlcv):,} ticks aggregated into {len(ohlcv)} bars at {freq} frequency. "
                f"\n\n"
                f"**OHLCV Components**: "
                f"Open = first trade price, High = maximum within bar, Low = minimum, "
                f"Close = last trade price, Volume = total qty traded. "
                f"VWAP = volume-weighted average price. "
                f"\n\n"
                f"**Realised Volatility** (Parkinson High/Low estimator): "
                f"σ_parkinson = √(1/(4·ln(2)) × (ln(H/L))²). "
                f"This uses intrabar range instead of just close-to-close returns. "
                f"More efficient than close-to-close (uses information from entire bar). "
                f"Recommended for high-frequency data. "
                f"\n\n"
                f"**Lesson 3 §5 Insight**: "
                f"The choice of aggregation frequency matters enormously for downstream analysis. "
                f"1-minute bars are good for intraday trading. 1-hour or 1-day for medium-term views. "
                f"Always resample BEFORE computing VaR, Sharpe, or other risk metrics. "
                f"Raw tick data = unusable for standard portfolio tools (too much microstructure noise). "
            )
            
            return Response({
                "source": source,
                "frequency": freq,
                "n_bars": len(ohlcv),
                "open_price": round(float(ohlcv["Open"].iloc[0]), 6),
                "close_price": round(float(ohlcv["Close"].iloc[-1]), 6),
                "high": round(float(ohlcv["High"].max()), 6),
                "low": round(float(ohlcv["Low"].min()), 6),
                "total_volume": round(float(ohlcv["Volume"].sum()), 2),
                "avg_realised_vol_annualised_pct": round(float(vol_est.mean() * 100), 2),
                "explanation": explanation,
                "chart_b64": chart_b64,
            })
        except Exception as e:
            return Response({"error": str(e), "traceback": traceback.format_exc()},
                          status=status.HTTP_500_INTERNAL_SERVER_ERROR)