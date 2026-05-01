"""
portfolios_and_tick_data_calcs.py
Financial Data — Module 3: Working with Portfolios and Tick Data
Lessons 1, 2, 3 — Complete real-life calculation engine.
 
Lesson 1: Portfolio Returns and Variance
  - Percent vs log returns, geometric vs arithmetic mean
  - Annualisation (both return types, correct formula for each)
  - Portfolio variance via w^T Σ w, covariance decomposition Σ = DRD
  - Partial derivative proof: why correlation drives portfolio variance
  - Efficient Frontier via 20,000 Dirichlet-sampled portfolios
  - Scipy-optimised tangency portfolio (max Sharpe), min-variance portfolio
  - Efficient Frontier curve via constrained optimisation at each target return
 
Lesson 2: Sharpe Ratio, Adjusted Returns, VaR / CVaR
  - Total returns, dividend-adjusted returns
  - Adjusted close via split-factor chain (Yahoo methodology)
  - Excess returns vs risk-free benchmark
  - Sharpe Ratio on efficient frontier: tangency portfolio + CML
  - Historical VaR & CVaR
  - Parametric VaR: normal distribution (Z-table)
  - Parametric VaR: Student-t (fat tails, dof fitting)
  - Monte Carlo VaR (10,000 simulations)
 
Lesson 3: Tick Data
  - What is tick data, UNIX time parsing (seconds / ms precision)
  - BTC/USDT Kraken format loading
  - RVN/USDT Binance multi-file loading + trade direction
  - AGLJ Level-1 (TOB) serial date conversion
  - Cleaning: zero/negative prices, negative spreads, split transactions (VWAP), intra-second quotes
  - Statistics: kurtosis, inter-trade intervals, duplicate analysis
  - Buying vs selling volume from is_buyer_maker
  - Order Flow Imbalance (OFI) cumulative signed volume
  - Resample tick → OHLCV bars (any frequency)
  - Realised kernel / intraday volatility estimation
"""
 
from __future__ import annotations
 
import glob
import io
import base64
import math
import traceback
from datetime import datetime, timedelta
from typing import Optional
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
 
sns.set_style("darkgrid")
 
# ── Design tokens ────────────────────────────────────────────────────────────
C = dict(
    bg="#0D1117", panel="#161B22", grid="#21262D",
    primary="#58A6FF", green="#3FB950", red="#F85149",
    yellow="#E3B341", purple="#D2A8FF", orange="#FFA657",
    white="#E6EDF3", muted="#8B949E",
)
 
# ── Internal helpers ─────────────────────────────────────────────────────────
 
def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=140,
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()
 
 
def _style(fig: plt.Figure, axes=None) -> plt.Figure:
    fig.patch.set_facecolor(C["bg"])
    for ax in (axes if axes else fig.get_axes()):
        ax.set_facecolor(C["panel"])
        ax.tick_params(colors=C["muted"], labelsize=8)
        ax.xaxis.label.set_color(C["white"])
        ax.yaxis.label.set_color(C["white"])
        ax.title.set_color(C["primary"])
        ax.title.set_fontsize(10)
        for spine in ax.spines.values():
            spine.set_edgecolor(C["grid"])
        ax.grid(color=C["grid"], linewidth=0.5, alpha=0.6)
    return fig
 
 
def _callout(ax, text, xy, color=None, fontsize=8):
    ax.annotate(text, xy=xy, fontsize=fontsize, color=C["white"],
        bbox=dict(boxstyle="round,pad=0.5", facecolor=C["panel"],
                  edgecolor=color or C["primary"], alpha=0.92, linewidth=1.2))
 
 
# ════════════════════════════════════════════════════════════════════════════
# LESSON 1 — Portfolio Returns and Variance
# ════════════════════════════════════════════════════════════════════════════
 
# ── 1.1  Return types ────────────────────────────────────────────────────────
 
def compute_all_returns(prices: pd.DataFrame) -> dict:
    """
    Compute percent returns, log returns, and all annualised metrics
    for every asset in prices (Date-indexed, price columns).
 
    Returns
    -------
    dict with keys:
        pct         – daily percent returns DataFrame
        log         – daily log returns DataFrame
        geom_mean   – geometric mean of daily pct returns (per asset)
        arith_mean  – arithmetic mean of daily log returns (per asset)
        annual_pct  – annualised pct return  (1+geom)^252 - 1
        annual_log  – annualised log return  arith*252 (additive)
        annual_eff  – annualised effective return from log:  e^(arith*252) - 1
        cumulative  – cumulative pct return  (1+r).prod()-1  per asset
        cum_log     – cumulative via log: e^sum(log_r)-1
    """
    pct = prices.pct_change().dropna()
    log_ = np.log(prices / prices.shift(1)).dropna()
 
    n = len(pct)
    geom = (1 + pct).prod() ** (1 / n) - 1
    arith = log_.mean()
 
    annual_pct = (1 + geom) ** 252 - 1
    annual_log = arith * 252
    annual_eff = np.exp(annual_log) - 1
    cum_pct = (1 + pct).prod() - 1
    cum_log = np.exp(log_.sum()) - 1
 
    return dict(
        pct=pct, log=log_,
        geom_mean=geom, arith_mean=arith,
        annual_pct=annual_pct, annual_log=annual_log, annual_eff=annual_eff,
        cumulative=cum_pct, cum_log=cum_log,
    )
 
 
def compute_portfolio_returns(prices: pd.DataFrame, weights: list | np.ndarray) -> dict:
    """
    Full portfolio return and risk calculation.
 
    r_p = r · w  (matrix notation, Lesson 1 §1)
    σ²_p = w^T Σ w  (Lesson 1 §6)
    Σ = D R D  (decomposition, Lesson 1 §6.2)
    """
    w = np.array(weights, dtype=float)
    if abs(w.sum() - 1) > 1e-6:
        raise ValueError(f"Weights must sum to 1, got {w.sum():.4f}")
    if any(w < 0):
        raise ValueError("Short-selling not allowed: all weights must be ≥ 0")
 
    ret = compute_all_returns(prices)
    pct = ret["pct"]
    log_ = ret["log"]
 
    # Portfolio series
    r_port_pct = pct @ w
    r_port_pct.name = "portfolio_pct_return"
    r_port_log = log_ @ w          # NOTE: this is an approximation for multi-asset
    r_port_log.name = "portfolio_log_return"
 
    # Annualised portfolio metrics
    n = len(pct)
    port_geom = (1 + r_port_pct).prod() ** (1 / n) - 1
    port_annual_pct = (1 + port_geom) ** 252 - 1
    port_annual_log = r_port_log.mean() * 252
 
    # Portfolio variance: σ²_p = w^T Σ w
    cov_mat = pct.cov()
    port_var = float(w @ cov_mat.values @ w)
    port_std = math.sqrt(port_var)
 
    # Decompose: Σ = D R D
    stds = pct.std()
    D = np.diag(stds.values)
    corr_mat = pct.corr()
 
    # Verify: D R D reconstructs Σ (up to floating point)
    sigma_reconstructed = D @ corr_mat.values @ D
    assert np.allclose(cov_mat.values, sigma_reconstructed, atol=1e-12), \
        "Σ = DRD decomposition failed"
 
    # Marginal contribution of each asset to portfolio variance
    # MCV_i = 2 * Σ_j w_j * Cov(i,j) = partial d(σ²_p)/d(w_i)
    mcv = 2 * (cov_mat.values @ w)
 
    # Partial derivative of portfolio variance w.r.t. each pairwise correlation
    # d(σ²_p)/d(ρ_ij) = w_i * w_j * σ_i * σ_j  (Lesson 1 §6.2)
    assets = pct.columns.tolist()
    n_assets = len(assets)
    d_sigma_d_rho = {}
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            key = f"{assets[i]}/{assets[j]}"
            d_sigma_d_rho[key] = round(
                float(w[i] * w[j] * stds.iloc[i] * stds.iloc[j]), 8
            )
 
    return dict(
        assets=assets,
        weights=weights,
        pct=pct,
        log=log_,
        r_port_pct=r_port_pct,
        r_port_log=r_port_log,
        port_annual_pct=port_annual_pct,
        port_annual_log=port_annual_log,
        port_var=port_var,
        port_std=port_std,
        cov_mat=cov_mat,
        corr_mat=corr_mat,
        asset_stds=stds,
        asset_annual_pct=ret["annual_pct"],
        asset_annual_log=ret["annual_log"],
        asset_cumulative=ret["cumulative"],
        marginal_contrib_to_var=dict(zip(assets, mcv.tolist())),
        d_portfolio_var_d_correlation=d_sigma_d_rho,
    )
 
 
def geometric_vs_arithmetic_demo(start_value: float = 100,
                                  period_returns: list[float] = None) -> dict:
    """
    Reproduce the Lesson 1 §3.1 example: show why arithmetic mean deceives
    and geometric mean reflects actual compounded growth.
    """
    if period_returns is None:
        period_returns = [0.20, -0.18]
 
    arith_mean = float(np.mean(period_returns))
 
    # Arithmetic path (wrong for compounding)
    arith_values = [start_value]
    for _ in period_returns:
        arith_values.append(arith_values[-1] * (1 + arith_mean))
 
    # Actual compounded path
    actual_values = [start_value]
    for r in period_returns:
        actual_values.append(actual_values[-1] * (1 + r))
 
    # Geometric mean
    geom_mean = (np.prod([1 + r for r in period_returns]) ** (1 / len(period_returns))) - 1
 
    # Geometric path
    geom_values = [start_value]
    for _ in period_returns:
        geom_values.append(geom_values[-1] * (1 + geom_mean))
 
    return dict(
        period_returns=period_returns,
        arithmetic_mean=arith_mean,
        geometric_mean=geom_mean,
        arithmetic_path=arith_values,
        actual_path=actual_values,
        geometric_path=geom_values,
        arithmetic_final=arith_values[-1],
        actual_final=actual_values[-1],
        geometric_final=geom_values[-1],
        error_from_arithmetic=arith_values[-1] - actual_values[-1],
    )
 
 
# ── 1.2  Efficient Frontier ───────────────────────────────────────────────────
 
def build_efficient_frontier(
    pct_returns: pd.DataFrame,
    risk_free_rate: float = 0.04,
    n_random: int = 20_000,
    n_frontier_points: int = 80,
) -> dict:
    """
    1) Monte-Carlo sample 20,000 Dirichlet-weighted portfolios (Lesson 1 §7)
    2) Scipy-optimise tangency portfolio (max Sharpe, Lesson 2 §3/4)
    3) Scipy-optimise minimum variance portfolio
    4) Trace efficient frontier via constrained optimisation at each target return
    5) Construct Capital Market Line (Lesson 2 §4)
 
    Returns full result dict including sorted frontier DataFrame.
    """
    n = pct_returns.shape[1]
    assets = pct_returns.columns.tolist()
    cov_ann = pct_returns.cov() * 252
    exp_ret = pct_returns.mean() * 252
 
    # ── Monte-Carlo cloud ────────────────────────────────────────────────────
    rng = np.random.default_rng(42)
    w_arr = rng.dirichlet(np.ones(n) * 0.7, size=n_random)
 
    mc_rets, mc_stds, mc_sharpes, mc_ws = [], [], [], []
    for w_ in w_arr:
        r_ = float(exp_ret @ w_)
        s_ = float(np.sqrt(w_ @ cov_ann.values @ w_))
        sh = (r_ - risk_free_rate) / s_ if s_ > 0 else -999
        mc_rets.append(r_); mc_stds.append(s_)
        mc_sharpes.append(sh); mc_ws.append(w_)
 
    df_mc = pd.DataFrame({"ret": mc_rets, "std": mc_stds,
                           "sharpe": mc_sharpes})
 
    # ── Tangency portfolio (max Sharpe via scipy) ────────────────────────────
    def neg_sharpe(w_):
        r_ = float(exp_ret @ w_)
        s_ = float(np.sqrt(w_ @ cov_ann.values @ w_))
        return -(r_ - risk_free_rate) / s_ if s_ > 0 else 999
 
    constraints = [{"type": "eq", "fun": lambda w_: w_.sum() - 1}]
    bounds = [(0, 1)] * n
    w0 = np.ones(n) / n
    tang_res = minimize(neg_sharpe, w0, method="SLSQP",
                        bounds=bounds, constraints=constraints,
                        options={"ftol": 1e-12, "maxiter": 1000})
    tang_w = tang_res.x
    tang_ret = float(exp_ret @ tang_w)
    tang_std = float(np.sqrt(tang_w @ cov_ann.values @ tang_w))
    tang_sharpe = (tang_ret - risk_free_rate) / tang_std
 
    # ── Minimum variance portfolio ────────────────────────────────────────────
    def port_std_fn(w_):
        return float(np.sqrt(w_ @ cov_ann.values @ w_))
 
    minv_res = minimize(port_std_fn, w0, method="SLSQP",
                        bounds=bounds, constraints=constraints,
                        options={"ftol": 1e-12})
    minv_w = minv_res.x
    minv_ret = float(exp_ret @ minv_w)
    minv_std = float(np.sqrt(minv_w @ cov_ann.values @ minv_w))
 
    # ── Efficient frontier curve ──────────────────────────────────────────────
    target_returns = np.linspace(minv_ret, df_mc["ret"].max() * 0.98,
                                 n_frontier_points)
    frontier_stds, frontier_rets = [], []
 
    for tgt in target_returns:
        cons = [
            {"type": "eq", "fun": lambda w_: w_.sum() - 1},
            {"type": "eq", "fun": lambda w_, t=tgt: exp_ret @ w_ - t},
        ]
        res = minimize(port_std_fn, w0, method="SLSQP",
                       bounds=bounds, constraints=cons,
                       options={"ftol": 1e-12})
        if res.success:
            frontier_stds.append(float(np.sqrt(res.x @ cov_ann.values @ res.x)))
            frontier_rets.append(tgt)
 
    # ── Capital Market Line ───────────────────────────────────────────────────
    cml_sigmas = np.linspace(0, max(mc_stds) * 1.05, 200)
    cml_rets = risk_free_rate + tang_sharpe * cml_sigmas
 
    return dict(
        assets=assets,
        risk_free_rate=risk_free_rate,
        # Cloud
        mc_df=df_mc,
        mc_weights=mc_ws,
        # Tangency
        tangency_weights={assets[i]: round(float(tang_w[i]), 4) for i in range(n)},
        tangency_ret=round(tang_ret * 100, 2),
        tangency_std=round(tang_std * 100, 2),
        tangency_sharpe=round(tang_sharpe, 4),
        # Min variance
        minvar_weights={assets[i]: round(float(minv_w[i]), 4) for i in range(n)},
        minvar_ret=round(minv_ret * 100, 2),
        minvar_std=round(minv_std * 100, 2),
        # Frontier curve
        frontier_stds=frontier_stds,
        frontier_rets=frontier_rets,
        # CML
        cml_sigmas=cml_sigmas.tolist(),
        cml_rets=cml_rets.tolist(),
        # Per-asset
        asset_exp_ret=exp_ret.to_dict(),
        asset_ann_std=(pct_returns.std() * np.sqrt(252)).to_dict(),
    )
 
 
# ── 1.3  Correlation → variance simulation ───────────────────────────────────
 
def simulate_correlation_variance_impact(
    n_assets: int = 100,
    n_corr_steps: int = 19,
    seed: int = 0,
) -> dict:
    """
    Reproduce Lesson 1 §6.2 simulation:
    Fix weights & individual variances; vary pairwise correlation interval.
    Returns correlation ranges, portfolio variances, and the partial derivative
    explanation linking each to d(σ²_p)/d(ρ_ij).
    """
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(n_assets))
    dof = 8
    variances = rng.chisquare(df=dof, size=n_assets)
    variances = variances / variances.max() * 0.003
    stds = np.sqrt(variances)
    D = np.diag(stds)
 
    corr_intervals, port_vars = [], []
    for j in range(n_corr_steps):
        low = round(-1 + j * 0.1, 1)
        R = np.zeros((n_assets, n_assets))
        for i in range(1, n_assets):
            R[i, :i] = rng.uniform(low, 1, i)
        R = R + R.T
        np.fill_diagonal(R, 1)
        pv = float(w @ D @ R @ D @ w)
        corr_intervals.append(f"({low}, 1)")
        port_vars.append(pv)
 
    return dict(
        corr_intervals=corr_intervals,
        portfolio_variances=port_vars,
        note=(
            "All weights and individual asset variances are held constant across steps. "
            "Only the range of allowed pairwise correlations changes. "
            "Because d(σ²_p)/d(ρ_ij) = w_i·w_j·σ_i·σ_j > 0 for all i,j "
            "(weights and stds are positive), portfolio variance strictly increases "
            "as assets become more positively correlated."
        ),
    )
 
 
# ════════════════════════════════════════════════════════════════════════════
# LESSON 2 — Sharpe Ratio, Adjusted Returns, VaR / CVaR
# ════════════════════════════════════════════════════════════════════════════
 
# ── 2.1  Adjusted close / split adjustment ───────────────────────────────────
 
def compute_adjusted_close(
    close: pd.Series,
    splits: dict[str, float],
    dividends: Optional[dict[str, float]] = None,
) -> pd.Series:
    """
    Reconstruct dividend & split-adjusted close using Yahoo methodology.
 
    splits:    {date_str: split_multiplier}   e.g. {"2020-08-31": 5}
    dividends: {date_str: dividend_per_share} e.g. {"2021-02-05": 0.22}
 
    The adjustment factor is applied to all prices BEFORE the event date,
    compounding multiple events correctly (earliest applied last).
    """
    adj = close.copy().astype(float)
 
    # Apply splits (divide past prices by multiplier)
    for date_str in sorted(splits, reverse=True):
        split_date = pd.to_datetime(date_str) - pd.Timedelta(days=1)
        adj.loc[:split_date] /= splits[date_str]
 
    # Apply dividends (subtract from past prices proportionally)
    if dividends:
        for date_str in sorted(dividends, reverse=True):
            div_date = pd.to_datetime(date_str) - pd.Timedelta(days=1)
            price_on_date = close.loc[date_str] if date_str in close.index.astype(str) else close.iloc[-1]
            factor = 1 - dividends[date_str] / price_on_date
            adj.loc[:div_date] *= factor
 
    return adj
 
 
def compute_total_and_excess_returns(
    prices: pd.DataFrame,
    dividends_per_asset: Optional[dict[str, dict[str, float]]] = None,
    benchmark_returns: Optional[pd.Series] = None,
    risk_free_daily: float = 0.0,
) -> dict:
    """
    Compute total returns, dividend-adjusted returns, and excess returns.
 
    Total Return = (P_T - P_0 + D + I) / P_0
    Dividend-Adjusted = (P_T - P_0 + D) / P_0
    Excess Return = r_portfolio - r_benchmark
    """
    pct = prices.pct_change().dropna()
    assets = prices.columns.tolist()
    results = {}
 
    for asset in assets:
        p0 = prices[asset].iloc[0]
        pt = prices[asset].iloc[-1]
        price_return = (pt - p0) / p0
 
        # Accumulate dividends
        divs = 0.0
        if dividends_per_asset and asset in dividends_per_asset:
            divs = sum(dividends_per_asset[asset].values())
 
        total_return = (pt - p0 + divs) / p0
        div_adj_return = (pt - p0 + divs) / p0  # same formula if no other income
 
        # Daily excess return
        excess = pct[asset] - risk_free_daily
        if benchmark_returns is not None:
            excess = pct[asset] - benchmark_returns
 
        results[asset] = dict(
            price_return_pct=round(price_return * 100, 3),
            total_return_pct=round(total_return * 100, 3),
            div_adj_return_pct=round(div_adj_return * 100, 3),
            cumulative_dividends=divs,
            excess_return_mean_daily=round(float(excess.mean()), 6),
            excess_return_annualised_pct=round(float(excess.mean() * 252 * 100), 3),
        )
 
    return results
 
 
# ── 2.2  Sharpe Ratio ─────────────────────────────────────────────────────────
 
def compute_sharpe_ratio(
    returns: pd.Series,
    risk_free_annual: float = 0.04,
    trading_days: int = 252,
) -> dict:
    """
    Annualised Sharpe Ratio (Lesson 2 §3).
 
    SR = (E[r] - rf) / σ  ×  √N
    """
    rf_daily = risk_free_annual / trading_days
    excess = returns - rf_daily
    sr = float(excess.mean() / excess.std() * math.sqrt(trading_days))
    ann_ret = float(returns.mean() * trading_days)
    ann_vol = float(returns.std() * math.sqrt(trading_days))
    sortino_denom = float(returns[returns < rf_daily].std() * math.sqrt(trading_days))
    sortino = (ann_ret - risk_free_annual) / sortino_denom if sortino_denom > 0 else np.nan
 
    return dict(
        sharpe_ratio=round(sr, 4),
        sortino_ratio=round(sortino, 4),
        annualised_return_pct=round(ann_ret * 100, 3),
        annualised_volatility_pct=round(ann_vol * 100, 3),
        risk_free_rate_annual_pct=round(risk_free_annual * 100, 2),
        n_trading_days_used=len(returns),
    )
 
 
# ── 2.3  VaR and CVaR — all four methods ─────────────────────────────────────
 
def compute_var_cvar_all_methods(
    returns: pd.Series,
    investment: float,
    confidence_levels: list[float] = (0.90, 0.95, 0.99),
    mc_simulations: int = 100_000,
    t_dof: int = 5,
) -> dict:
    """
    All four VaR methods (Lesson 2 §6-8) plus CVaR where applicable.
 
    Historical: direct quantile of empirical returns
    Parametric-Normal: μ + σ·Z_α  (Z from normal table)
    Parametric-t: √((dof-2)/dof) · t_α · σ + μ
    Monte Carlo: simulate returns → sort → quantile
 
    Returns per confidence level:
        historical_var_pct / dollar
        historical_cvar_pct / dollar  (Expected Shortfall)
        norm_var_pct / dollar
        norm_cvar_pct / dollar
        t_var_pct / dollar
        mc_var_pct / dollar
        mc_cvar_pct / dollar
    """
    mu = returns.mean()
    sigma = returns.std()
 
    rng = np.random.default_rng(42)
    mc_sim = rng.normal(mu, sigma, mc_simulations)
 
    # Fit t-distribution to data
    dof_fitted, loc_t, scale_t = stats.t.fit(returns)
    dof_use = max(t_dof, 2.5)   # must be > 2 for variance to exist
 
    out = {}
    for cl in confidence_levels:
        alpha = 1 - cl
 
        # Historical
        h_var = float(np.quantile(returns, alpha))
        h_cvar = float(returns[returns <= h_var].mean())
        h_var_norm_cvar = float(mu - sigma * stats.norm.pdf(stats.norm.ppf(cl)) / alpha)
 
        # Parametric normal
        z_alpha = stats.norm.ppf(alpha)
        n_var = float(mu + sigma * z_alpha)
        n_cvar = float(mu - sigma * stats.norm.pdf(stats.norm.ppf(cl)) / alpha)
 
        # Parametric t (Lesson 2 §7.3: rescale so variance matches empirical)
        scale_factor = math.sqrt((dof_use - 2) / dof_use)
        t_var = float(scale_factor * stats.t.ppf(alpha, dof_use) * sigma + mu)
 
        # Monte Carlo
        mc_var = float(np.percentile(mc_sim, alpha * 100))
        mc_cvar = float(mc_sim[mc_sim <= mc_var].mean())
 
        out[cl] = dict(
            historical_var_pct=round(h_var * 100, 4),
            historical_cvar_pct=round(h_cvar * 100, 4),
            historical_var_dollar=round(h_var * investment, 2),
            historical_cvar_dollar=round(h_cvar * investment, 2),
            norm_var_pct=round(n_var * 100, 4),
            norm_cvar_pct=round(n_cvar * 100, 4),
            norm_var_dollar=round(n_var * investment, 2),
            norm_cvar_dollar=round(n_cvar * investment, 2),
            t_var_pct=round(t_var * 100, 4),
            t_var_dollar=round(t_var * investment, 2),
            mc_var_pct=round(mc_var * 100, 4),
            mc_cvar_pct=round(mc_cvar * 100, 4),
            mc_var_dollar=round(mc_var * investment, 2),
            mc_cvar_dollar=round(mc_cvar * investment, 2),
        )
 
    return dict(
        results=out,
        return_statistics=dict(
            mean_daily=round(mu * 100, 4),
            std_daily=round(sigma * 100, 4),
            kurtosis=round(float(returns.kurt()), 3),
            skewness=round(float(returns.skew()), 3),
            n_observations=len(returns),
            fitted_t_dof=round(float(dof_fitted), 2),
        ),
    )
 
 
# ════════════════════════════════════════════════════════════════════════════
# LESSON 3 — Tick Data
# ════════════════════════════════════════════════════════════════════════════
 
# ── 3.1  Loaders ─────────────────────────────────────────────────────────────
 
def load_btc_kraken(filepath: str) -> pd.DataFrame:
    """
    Load Kraken BTC/USDT tick CSV (no header).
    Columns: UNIX_time (seconds), price, volume.
    """
    df = pd.read_csv(filepath, names=["UNIX_time", "price", "volume"])
    df["timestamp"] = pd.to_datetime(df["UNIX_time"], unit="s")
    df = df.sort_values("timestamp").set_index("timestamp")
    df["price"] = df["price"].astype(float)
    df["volume"] = df["volume"].astype(float)
    return df
 
 
def load_rvn_binance(file_list: list[str]) -> pd.DataFrame:
    """
    Load Binance RVN/USDT tick CSVs (no header, millisecond timestamps).
    Columns: id, price, qty, base_qty, UNIX_time_ms, is_buyer_maker, is_best_match
    """
    cols = ["id", "price", "qty", "base_qty", "UNIX_time", "is_buyer_maker", "is_best_match"]
    frames = [pd.read_csv(f, names=cols) for f in sorted(file_list)]
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("UNIX_time")
 
    # Validate and drop redundant columns
    assert (np.isclose(df["price"] * df["qty"], df["base_qty"], atol=1e-4)).mean() > 0.99, \
        "base_qty ≠ price×qty — unexpected data format"
    assert df["id"].duplicated().sum() == 0, "Duplicate trade IDs found"
    assert (~df["is_best_match"]).sum() == 0, "Trades not at best price found"
 
    df = df.drop(columns=["id", "base_qty", "is_best_match"])
    df["timestamp"] = pd.to_datetime(df["UNIX_time"], unit="ms")
    df["is_buyer_maker"] = df["is_buyer_maker"].astype(bool)
    df = df.sort_values("timestamp").set_index("timestamp")
    return df
 
 
def _serial_date_to_datetime(serial: float) -> str:
    """
    Convert MATLAB/Excel serial date to human-readable datetime.
    Base: Jan 1, 0001. Adjust by 367 for year-0 offset (Lesson 3 §6).
    """
    base = datetime(1, 1, 1)
    days = int(serial)
    frac = serial - days
    dt = base + timedelta(days=days - 367) + timedelta(seconds=frac * 86400)
    return dt.strftime("%Y-%m-%d %H:%M:%S")
 
 
def load_l1_aglj(filepath: str) -> pd.DataFrame:
    """
    Load Level-1 (TOB) AGLJ/ZAR tick data with serial date timestamps.
    Applies the serial-date → datetime conversion (Lesson 3 §6).
    """
    cols = ["RIC", "DateTimeL", "Type", "Price", "Volume", "L1 Bid", "L1 Ask", "Trade Sign"]
    df = pd.read_csv(filepath, names=cols, skiprows=1)
    df = df.sort_values("DateTimeL")
    df["timestamp"] = df["DateTimeL"].apply(_serial_date_to_datetime)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")
    df["Type"] = df["Type"].str.strip()
    return df
 
 
# ── 3.2  Cleaning pipeline ────────────────────────────────────────────────────
 
def clean_btc_splits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate split transactions (same UNIX second) using VWAP price.
    A 'split transaction' = one large order partially filled at multiple
    sub-second prints sharing the same second-precision timestamp.
    (Lesson 3 §3 — dataset 1 analysis)
    """
    g = df.groupby("UNIX_time")
    agg = pd.DataFrame({
        "UNIX_time": g["UNIX_time"].first(),
        "volume":    g["volume"].sum(),
        "price":     (df["price"] * df["volume"]).groupby(df["UNIX_time"]).sum() / g["volume"].sum(),
    })
    agg.index = df.index.drop_duplicates(keep="first")
    return agg
 
 
def clean_l1_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline for Level-1 data (Lesson 3 §6 cleaning section).
 
    Steps applied in order:
    1. Remove zero/negative prices, quotes, volumes
    2. Remove negative spreads (bid > ask → impossible)
    3. Aggregate split trade transactions → VWAP
    4. Keep only last quote per unique timestamp (intra-second dedup)
    5. Recombine trades and quotes, sort by timestamp
    """
    trades = df[df["Type"] == "Trade"].copy()
    quotes = df[df["Type"] == "Quote"].copy()
 
    # Step 1 — remove invalid prices and volumes
    quotes = quotes[(quotes["L1 Bid"] > 0) & (quotes["L1 Ask"] > 0)]
    trades = trades[trades["Price"] > 0]
    trades = trades[trades["Volume"] > 0]
 
    # Step 2 — remove negative spreads
    neg_spread = quotes[quotes["L1 Ask"] - quotes["L1 Bid"] < 0].index
    quotes = quotes.drop(index=neg_spread)
 
    # Step 3 — aggregate split trades (VWAP)
    g_t = trades.groupby("DateTimeL")
    u_trades = pd.DataFrame({
        "DateTimeL":    g_t["DateTimeL"].first(),
        "Volume":       g_t["Volume"].sum(),
        "Price":        (trades["Price"] * trades["Volume"]).groupby(trades["DateTimeL"]).sum()
                         / g_t["Volume"].sum(),
        "Trade Sign":   g_t["Trade Sign"].first(),
        "Type":         "Trade",
    })
    u_trades.index = trades.index.drop_duplicates(keep="first")
 
    # Step 4 — last quote per timestamp
    g_q = quotes.groupby("DateTimeL")
    u_quotes = pd.DataFrame({
        "DateTimeL": g_q["DateTimeL"].last(),
        "L1 Bid":    g_q["L1 Bid"].last(),
        "L1 Ask":    g_q["L1 Ask"].last(),
        "Type":      "Quote",
    })
    u_quotes.index = quotes.index.drop_duplicates(keep="last")
 
    # Step 5 — merge and sort
    combined = pd.concat([u_trades, u_quotes]).sort_index()
    return combined
 
 
# ── 3.3  Tick statistics ──────────────────────────────────────────────────────
 
def compute_tick_statistics(df: pd.DataFrame,
                             price_col: str = "price",
                             time_col: str = "UNIX_time") -> dict:
    """
    Core descriptive statistics for raw tick data (Lesson 3 §3).
    - Split transaction analysis
    - Inter-trade interval distribution
    - Return kurtosis (fat-tail indicator)
    - Volume distribution
    """
    intervals = df[time_col].diff().dropna()
    dup_mask = df[time_col].duplicated(keep=False)
    n_dup = int(dup_mask.sum())
    pct_dup = round(n_dup / len(df) * 100, 3)
    vol_in_dup = float((dup_mask * df.get("volume", df.get("qty", 0))).sum())
    total_vol = float(df.get("volume", df.get("qty", pd.Series([0]))).sum())
    pct_vol_dup = round(vol_in_dup / total_vol * 100, 3) if total_vol > 0 else 0.0
 
    price_returns = df[price_col].pct_change().dropna()
 
    return dict(
        total_ticks=len(df),
        n_split_transactions=n_dup,
        pct_split_transactions=pct_dup,
        pct_volume_in_splits=pct_vol_dup,
        interval_stats=dict(
            median_sec=round(float(intervals.median()), 4),
            mean_sec=round(float(intervals.mean()), 4),
            max_sec=round(float(intervals.max()), 2),
            pct_zero=round((intervals == 0).mean() * 100, 2),
        ),
        return_distribution=dict(
            kurtosis=round(float(price_returns.kurt()), 3),
            skewness=round(float(price_returns.skew()), 3),
            std_pct=round(float(price_returns.std() * 100), 6),
            min_pct=round(float(price_returns.min() * 100), 4),
            max_pct=round(float(price_returns.max() * 100), 4),
        ),
        volume_stats=dict(
            total=round(total_vol, 4),
            mean_per_tick=round(total_vol / len(df), 6),
        ),
    )
 
 
# ── 3.4  Buying / selling pressure & OFI ─────────────────────────────────────
 
def compute_order_flow_imbalance(df: pd.DataFrame) -> dict:
    """
    Compute Order Flow Imbalance (OFI) from Binance-format tick data.
    (Lesson 3 §7 — signed volume approach)
 
    is_buyer_maker = True  → seller was the taker (supply pressure)
    is_buyer_maker = False → buyer was the taker (demand pressure)
 
    Buying volume  = qty × (NOT is_buyer_maker)
    Selling volume = qty × is_buyer_maker
    OFI_cumulative = cumsum(signed volume)
 
    sign convention: +1 for buyer-initiated, -1 for seller-initiated
    """
    qty = df["qty"]
    is_sell = df["is_buyer_maker"].astype(float)   # 1 if sell-initiated
    is_buy = (~df["is_buyer_maker"]).astype(float)  # 1 if buy-initiated
 
    buying_vol = qty * is_buy
    selling_vol = qty * is_sell
    signed_vol = buying_vol - selling_vol
    ofi = signed_vol.cumsum()
 
    prices = df["price"]
    corr_ofi_price = float(np.corrcoef(prices.values, ofi.values)[0, 1])
 
    return dict(
        buying_volume=float(buying_vol.sum()),
        selling_volume=float(selling_vol.sum()),
        net_pressure="BUYING" if buying_vol.sum() > selling_vol.sum() else "SELLING",
        buying_pct=round(float(buying_vol.sum() / (buying_vol.sum() + selling_vol.sum()) * 100), 2),
        selling_pct=round(float(selling_vol.sum() / (buying_vol.sum() + selling_vol.sum()) * 100), 2),
        ofi_series=ofi,
        price_series=prices,
        pearson_corr_ofi_price=round(corr_ofi_price, 4),
    )
 
 
def compute_l1_ofi(clean_l1: pd.DataFrame) -> dict:
    """
    OFI from Level-1 data using Trade Sign column.
    Trade Sign: +1 = buyer-initiated, -1 = seller-initiated.
    """
    trades = clean_l1[clean_l1["Type"] == "Trade"].copy()
    signed_vol = trades["Volume"] * trades["Trade Sign"]
    ofi = signed_vol.cumsum()
    prices = trades["Price"]
    corr = float(np.corrcoef(prices.values, ofi.values)[0, 1])
    return dict(
        ofi_series=ofi,
        price_series=prices,
        pearson_corr_ofi_price=round(corr, 4),
    )
 
 
# ── 3.5  Resample tick → OHLCV ───────────────────────────────────────────────
 
def resample_to_ohlcv(
    df: pd.DataFrame,
    freq: str = "1min",
    price_col: str = "price",
    volume_col: str = "volume",
) -> pd.DataFrame:
    """
    Aggregate tick data into time-based OHLCV bars (Lesson 3 §5).
    freq: any pandas offset alias — "1min", "5min", "1H", "1D", etc.
    """
    ohlcv = df[price_col].resample(freq).agg(
        Open="first", High="max", Low="min", Close="last"
    )
    ohlcv["Volume"] = df[volume_col].resample(freq).sum()
    ohlcv["VWAP"] = (
        (df[price_col] * df[volume_col]).resample(freq).sum() /
        df[volume_col].resample(freq).sum()
    )
    ohlcv["N_Trades"] = df[price_col].resample(freq).count()
    ohlcv = ohlcv.dropna(subset=["Open"])
    return ohlcv
 
 
def compute_intraday_realised_volatility(
    ohlcv: pd.DataFrame,
    method: str = "parkinson",
) -> pd.Series:
    """
    Estimate intraday realised volatility from OHLCV data.
 
    method="close_to_close": σ = std of log(Close_t / Close_{t-1})
    method="parkinson":      σ = sqrt(1/(4 ln2) * (ln(H/L))²)  (Parkinson estimator)
                             More efficient than C2C — uses intrabar H/L range.
    method="garman_klass":   Combines open, high, low, close for max efficiency.
 
    Returns annualised volatility series (assuming freq aligns to 252 trading days).
    """
    if method == "close_to_close":
        log_ret = np.log(ohlcv["Close"] / ohlcv["Close"].shift(1)).dropna()
        return log_ret.rolling(20).std() * np.sqrt(252)
 
    elif method == "parkinson":
        pk = np.sqrt(
            1 / (4 * math.log(2)) *
            np.log(ohlcv["High"] / ohlcv["Low"]) ** 2
        )
        return pk.rolling(20).mean() * np.sqrt(252)
 
    elif method == "garman_klass":
        h, l, c, o = ohlcv["High"], ohlcv["Low"], ohlcv["Close"], ohlcv["Open"]
        gk = np.sqrt(
            0.5 * np.log(h / l) ** 2 -
            (2 * math.log(2) - 1) * np.log(c / o) ** 2
        )
        return gk.rolling(20).mean() * np.sqrt(252)
 
    else:
        raise ValueError(f"Unknown volatility method: {method!r}")
 
 
# ════════════════════════════════════════════════════════════════════════════
# CHARTS — one rich chart function per major concept
# ════════════════════════════════════════════════════════════════════════════
 
def chart_return_types(prices: pd.DataFrame, asset: str) -> str:
    """
    4-panel chart: price history, pct vs log returns scatter, rolling divergence,
    cumulative wealth comparison.
    """
    p = prices[asset].dropna()
    pct = p.pct_change().dropna()
    log_ = np.log(p / p.shift(1)).dropna()
 
    fig = plt.figure(figsize=(16, 11), facecolor=C["bg"])
    gs = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.35)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]
    _style(fig, axes)
 
    # Panel 1: Price
    axes[0].plot(p, color=C["primary"], linewidth=0.9)
    axes[0].set_title(f"{asset} Price")
    axes[0].set_ylabel("Price")
 
    # Panel 2: Pct vs Log scatter
    axes[1].scatter(pct.values, log_.values, s=0.8, alpha=0.3, color=C["green"])
    lims = [min(pct.min(), log_.min()) * 1.1, max(pct.max(), log_.max()) * 1.1]
    axes[1].plot(lims, lims, color=C["red"], linewidth=1, linestyle="--", label="y=x (identical)")
    axes[1].set_xlabel("Percent Return")
    axes[1].set_ylabel("Log Return")
    axes[1].set_title("Pct vs Log Return — Divergence at Extremes")
    axes[1].legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
    _callout(axes[1],
        "Points off the diagonal = periods\nwhere the two return types differ.\n"
        "E[log] ≈ E[pct] - σ²/2  (Jensen's inequality)",
        xy=(pct.quantile(0.02), log_.quantile(0.95)), fontsize=7)
 
    # Panel 3: Rolling divergence vs price
    diff = (pct.rolling(15).mean() - log_.rolling(15).mean()).dropna()
    ax3 = axes[2]
    ax3b = ax3.twinx()
    ax3b.set_facecolor(C["panel"])
    ax3b.plot(p, color=C["muted"], linewidth=0.5, alpha=0.5, label="Price")
    ax3.plot(diff, color=C["red"], linewidth=0.8, label="15-day rolling Δ(pct - log)")
    ax3.axhline(0, color=C["grid"], linewidth=0.5, linestyle="--")
    ax3.set_title("Divergence Spikes During Volatility (15-day Rolling)")
    ax3.set_ylabel("Δ Return", color=C["red"])
    ax3.set_xlabel("Date")
    ax3b.set_ylabel("Price", color=C["muted"])
    ax3.legend(fontsize=7, loc="upper left", facecolor=C["panel"], labelcolor=C["white"])
 
    # Panel 4: Cumulative wealth comparison
    cum_pct = (1 + pct).cumprod()
    cum_log = np.exp(log_.cumsum())
    axes[3].plot(cum_pct, color=C["green"], linewidth=0.9, label="(1+pct).cumprod()")
    axes[3].plot(cum_log, color=C["yellow"], linewidth=0.9, linestyle="--", label="exp(Σ log_r)")
    axes[3].set_title("Cumulative Wealth — Both Methods Should Match")
    axes[3].set_ylabel("Growth of $1")
    axes[3].set_xlabel("Date")
    axes[3].legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
    _callout(axes[3],
        "If these two lines diverge, something is wrong\n"
        "in the calculation. They should be identical.",
        xy=(cum_pct.index[10], cum_pct.max() * 0.5), fontsize=7)
 
    fig.suptitle(f"Percent vs Log Returns — {asset}: Every Angle", fontsize=13,
                 color=C["primary"], fontweight="bold", y=1.01)
    return _fig_to_b64(fig)
 
 
def chart_geometric_vs_arithmetic(result: dict) -> str:
    """
    Reproduce the Lesson 1 §3.1 worked example visually: 3 paths on one chart.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=C["bg"])
    _style(fig, axes)
 
    periods = list(range(len(result["period_returns"]) + 1))
    axes[0].plot(periods, result["actual_path"], color=C["green"], marker="o",
                 linewidth=2, label=f"Actual compounded path (ends at {result['actual_final']:.2f})")
    axes[0].plot(periods, result["arithmetic_path"], color=C["red"], marker="s",
                 linewidth=2, linestyle="--", label=f"Arithmetic mean path (ends at {result['arithmetic_final']:.2f})")
    axes[0].plot(periods, result["geometric_path"], color=C["yellow"], marker="^",
                 linewidth=2, linestyle=":", label=f"Geometric mean path (ends at {result['geometric_final']:.2f})")
 
    axes[0].set_title("Arithmetic Mean Overestimates Compounded Growth")
    axes[0].set_ylabel("Portfolio Value")
    axes[0].set_xlabel("Period")
    axes[0].legend(fontsize=8, facecolor=C["panel"], labelcolor=C["white"])
 
    _callout(axes[0],
        f"Period returns: {[f'{r:+.0%}' for r in result['period_returns']]}\n"
        f"Arithmetic mean: {result['arithmetic_mean']:+.2%}\n"
        f"Geometric mean:  {result['geometric_mean']:+.2%}\n"
        f"Error from using arithmetic: {result['error_from_arithmetic']:+.2f} units",
        xy=(0.05, min(result["actual_path"]) * 1.01), fontsize=8)
 
    # Right panel: bar of errors
    methods = ["Arithmetic\nPath", "Geometric\nPath", "Actual\nPath"]
    finals = [result["arithmetic_final"], result["geometric_final"], result["actual_final"]]
    colors = [C["red"], C["yellow"], C["green"]]
    bars = axes[1].bar(methods, finals, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    for b, v in zip(bars, finals):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1,
                     f"{v:.2f}", ha="center", color=C["white"], fontsize=10, fontweight="bold")
    axes[1].set_title("Final Portfolio Value by Method")
    axes[1].set_ylabel("Value")
    _callout(axes[1],
        "Only geometric mean correctly predicts\n"
        "the actual compounded end value.\n"
        "Use arithmetic mean ONLY for expected\n"
        "returns in statistical / optimisation models.",
        xy=(0.1, min(finals) * 0.98), fontsize=8)
 
    fig.suptitle("Geometric vs Arithmetic Mean — Why the Distinction Matters",
                 fontsize=13, color=C["primary"], fontweight="bold")
    return _fig_to_b64(fig)
 
 
def chart_portfolio_risk_return(port_result: dict) -> str:
    """
    3-panel: volatility bars, total return bars, correlation heatmap.
    """
    assets = port_result["assets"]
    asset_stds = port_result["asset_stds"]
    port_std = port_result["port_std"]
    asset_cum = port_result["asset_cumulative"]
    port_cum = float((1 + port_result["r_port_pct"]).prod() - 1)
    corr_mat = port_result["corr_mat"]
    mcv = port_result["marginal_contrib_to_var"]
 
    fig = plt.figure(figsize=(17, 10), facecolor=C["bg"])
    gs = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.4)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, :])
    _style(fig, [ax1, ax2, ax3, ax4])
 
    # Volatility
    stds_vals = [asset_stds[a] * 100 for a in assets]
    bars = ax1.bar(assets, stds_vals, color=C["blue"], alpha=0.85, edgecolor="white")
    ax1.axhline(port_std * 100, color=C["red"], linewidth=2, linestyle="--",
                label=f"Portfolio σ: {port_std*100:.2f}%")
    for b, v in zip(bars, stds_vals):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02,
                 f"{v:.2f}%", ha="center", fontsize=7, color=C["white"])
    ax1.set_title("Daily Volatility: Asset vs Portfolio")
    ax1.set_ylabel("Daily Std (%)")
    ax1.legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
 
    # Total returns
    ret_cols = [C["green"] if asset_cum[a] > 0 else C["red"] for a in assets]
    bars2 = ax2.bar(assets, [asset_cum[a] * 100 for a in assets], color=ret_cols, alpha=0.85, edgecolor="white")
    ax2.axhline(port_cum * 100, color=C["yellow"], linewidth=2, linestyle="--",
                label=f"Portfolio total: {port_cum*100:.1f}%")
    for b, v in zip(bars2, [asset_cum[a] * 100 for a in assets]):
        ax2.text(b.get_x() + b.get_width()/2,
                 b.get_height() + (1 if v > 0 else -5),
                 f"{v:.1f}%", ha="center", fontsize=7, color=C["white"])
    ax2.set_title("Total Return (Full Period)")
    ax2.set_ylabel("Total Return (%)")
    ax2.legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
 
    # Marginal contribution to variance
    mcv_vals = [mcv[a] * 1e6 for a in assets]   # scale for display
    colors_mcv = [C["orange"] if v > 0 else C["green"] for v in mcv_vals]
    ax3.bar(assets, mcv_vals, color=colors_mcv, alpha=0.85, edgecolor="white")
    ax3.set_title("Marginal Contribution to Portfolio Variance")
    ax3.set_ylabel("∂(σ²_p)/∂(w_i)  ×10⁻⁶")
    _callout(ax3,
        "Taller bar = adding more of this\nasset increases portfolio risk more.\n"
        "Drive weight changes from here, not\njust from individual volatility alone.",
        xy=(0, max(mcv_vals) * 0.5), fontsize=7)
 
    # Correlation heatmap
    im = ax4.imshow(corr_mat.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax4.set_xticks(range(len(assets))); ax4.set_yticks(range(len(assets)))
    ax4.set_xticklabels(assets, fontsize=8, color=C["white"])
    ax4.set_yticklabels(assets, fontsize=8, color=C["white"])
    for i in range(len(assets)):
        for j in range(len(assets)):
            ax4.text(j, i, f"{corr_mat.values[i, j]:.2f}",
                     ha="center", va="center", fontsize=8,
                     color="black" if abs(corr_mat.values[i, j]) < 0.5 else "white")
    plt.colorbar(im, ax=ax4, label="Pearson Correlation")
    ax4.set_title("Pairwise Correlation Matrix — Σ = DRD (D = diagonal std matrix)")
    _callout(ax4,
        "High positive correlation (red) = assets move together = less diversification.\n"
        "Portfolio variance = w^T Σ w and ∂(σ²_p)/∂(ρ_ij) = w_i·w_j·σ_i·σ_j > 0.\n"
        "This proves: higher correlation ALWAYS increases portfolio variance, all else equal.",
        xy=(-0.4, len(assets) - 0.5), fontsize=8)
 
    fig.suptitle("Portfolio Risk Decomposition — Variance, Returns, Correlations",
                 fontsize=13, color=C["primary"], fontweight="bold")
    return _fig_to_b64(fig)
 
 
def chart_correlation_variance_impact(sim: dict) -> str:
    """Bar + line chart of portfolio variance vs correlation interval."""
    fig, ax = plt.subplots(figsize=(13, 5), facecolor=C["bg"])
    _style(fig, [ax])
 
    x = range(len(sim["corr_intervals"]))
    pvars = sim["portfolio_variances"]
    bar_colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(pvars)))
    ax.bar(x, pvars, color=bar_colors, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.plot(x, pvars, color=C["primary"], linewidth=2, marker="o", markersize=4, zorder=5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(sim["corr_intervals"], rotation=45, fontsize=7)
    ax.set_xlabel("Correlation Range Sampled (low bound, 1)")
    ax.set_ylabel("Portfolio Variance")
    ax.set_title("How Pairwise Correlation Alone Drives Portfolio Risk\n"
                 "(Weights and individual variances are FIXED — only correlations change)")
    _callout(ax,
        "Left: assets can be negatively correlated (hedging).\n"
        "Right: all assets move together — no diversification benefit.\n"
        "This is WHY crisis periods hurt portfolios:\n"
        "correlations spike to 1 and variance explodes.\n\n"
        "Proof: d(σ²_p)/d(ρ_ij) = w_i·w_j·σ_i·σ_j > 0  for all i,j",
        xy=(1, max(pvars) * 0.65), fontsize=8)
 
    fig.suptitle("The Correlation Effect on Portfolio Variance — Lesson 1 §6.2 Simulation",
                 fontsize=12, color=C["primary"], fontweight="bold")
    return _fig_to_b64(fig)
 
 
def chart_efficient_frontier(eff: dict) -> str:
    """
    Full efficient frontier chart with CML, tangency, min-variance, asset labels.
    Lesson 2 §3-4 style.
    """
    df = eff["mc_df"]
    assets = eff["assets"]
    tang_std = eff["tangency_std"] / 100
    tang_ret = eff["tangency_ret"] / 100
    minv_std = eff["minvar_std"] / 100
    minv_ret = eff["minvar_ret"] / 100
    rfr = eff["risk_free_rate"]
 
    fig, ax = plt.subplots(figsize=(14, 9), facecolor=C["bg"])
    _style(fig, [ax])
 
    # Cloud coloured by Sharpe
    sc = ax.scatter(df["std"], df["ret"], c=df["sharpe"], cmap="plasma",
                    alpha=0.35, s=3, rasterized=True)
    plt.colorbar(sc, ax=ax, label="Sharpe Ratio", shrink=0.7)
 
    # Efficient frontier curve
    if eff["frontier_stds"]:
        ax.plot(eff["frontier_stds"], eff["frontier_rets"],
                color=C["green"], linewidth=2.5, label="Efficient Frontier", zorder=5)
 
    # CML
    ax.plot(eff["cml_sigmas"], eff["cml_rets"],
            color=C["yellow"], linewidth=2, linestyle="--",
            label=f"Capital Market Line (slope = Sharpe {eff['tangency_sharpe']:.2f})", zorder=5)
 
    # Special points
    ax.scatter(tang_std, tang_ret, color="gold", s=300, marker="*", zorder=10,
               label=f"Tangency Portfolio (Sharpe={eff['tangency_sharpe']:.2f})")
    ax.scatter(minv_std, minv_ret, color=C["purple"], s=150, marker="D", zorder=10,
               label=f"Min Variance Portfolio")
    ax.scatter(0, rfr, color=C["white"], s=120, marker="^", zorder=10,
               label=f"Risk-Free Asset ({rfr*100:.1f}%)")
 
    # Individual assets
    for asset in assets:
        std_a = eff["asset_ann_std"][asset]
        ret_a = eff["asset_exp_ret"][asset]
        ax.scatter(std_a, ret_a, color=C["red"], s=80, zorder=8)
        ax.annotate(asset, xy=(std_a, ret_a), xytext=(5, 5),
                    textcoords="offset points", color=C["orange"], fontsize=9, fontweight="bold")
 
    ax.axhline(rfr, color=C["grid"], linewidth=0.5, linestyle=":")
    ax.set_xlabel("Annual Portfolio Volatility (Standard Deviation)")
    ax.set_ylabel("Annual Expected Return")
    ax.set_title("Efficient Frontier, Capital Market Line, Tangency Portfolio")
    ax.legend(fontsize=8, facecolor=C["panel"], labelcolor=C["white"], loc="upper left")
 
    _callout(ax,
        "Every dot = one possible portfolio.\n"
        "Green curve = efficient frontier: highest return for each risk level.\n"
        "Yellow line = CML: ANY mix of cash + tangency portfolio.\n"
        "Gold star = optimal portfolio (max Sharpe).\n"
        "Anything below CML is sub-optimal — you can always do better.",
        xy=(df["std"].max() * 0.52, rfr * 1.1), fontsize=8)
 
    fig.suptitle("Efficient Frontier & Capital Market Line — Lessons 1 & 2",
                 fontsize=13, color=C["primary"], fontweight="bold")
    return _fig_to_b64(fig)
 
 
def chart_var_full_dashboard(
    returns: pd.Series,
    investment: float,
    cl: float = 0.95,
    asset_label: str = "Asset",
) -> str:
    """
    5-panel VaR dashboard: return dist + tail shading, dollar impact card,
    method comparison bar, MC P&L histogram, Q-Q plot vs Normal.
    """
    result_all = compute_var_cvar_all_methods(returns, investment, [cl])
    r = result_all["results"][cl]
    stats_r = result_all["return_statistics"]
 
    mu = returns.mean(); sigma = returns.std()
    h_var = r["historical_var_pct"] / 100
    h_cvar = r["historical_cvar_pct"] / 100
    n_var = r["norm_var_pct"] / 100
    t_var = r["t_var_pct"] / 100
    mc_var = r["mc_var_pct"] / 100
 
    # MC simulation for histogram
    rng = np.random.default_rng(2024)
    mc_sim = rng.normal(mu, sigma, 10_000)
    mc_pnl = mc_sim * investment
 
    fig = plt.figure(figsize=(18, 11), facecolor=C["bg"])
    gs = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.38)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])
    all_axes = [ax1, ax2, ax3, ax4, ax5, ax6]
    _style(fig, all_axes)
 
    # ── Panel 1: Return distribution + VaR lines ─────────────────────────────
    x_range = np.linspace(returns.min(), returns.max(), 400)
    norm_pdf = stats.norm.pdf(x_range, mu, sigma)
    ax1.hist(returns, bins=80, density=True, alpha=0.5, color=C["blue"], edgecolor="none")
    ax1.plot(x_range, norm_pdf, color=C["yellow"], linewidth=1.2, label="Normal fit")
    ax1.axvline(h_var, color=C["red"], linewidth=2, linestyle="--",
                label=f"Hist VaR {cl*100:.0f}%: {r['historical_var_pct']:.2f}%")
    ax1.axvline(h_cvar, color=C["purple"], linewidth=2, linestyle=":",
                label=f"Hist CVaR: {r['historical_cvar_pct']:.2f}%")
    tail = x_range <= h_var
    ax1.fill_between(x_range[tail], 0, norm_pdf[tail], alpha=0.3, color=C["red"],
                     label="Loss Tail")
    ax1.set_title("Return Distribution & Risk Thresholds")
    ax1.set_xlabel("Daily Return")
    ax1.set_ylabel("Density")
    ax1.legend(fontsize=6, facecolor=C["panel"], labelcolor=C["white"])
 
    # ── Panel 2: Method comparison ────────────────────────────────────────────
    labels = ["Historical", "Normal", "t-dist", "Monte Carlo"]
    vals = [abs(r["historical_var_pct"]), abs(r["norm_var_pct"]),
            abs(r["t_var_pct"]), abs(r["mc_var_pct"])]
    colors2 = [C["red"], C["yellow"], C["orange"], C["primary"]]
    bars = ax2.bar(labels, vals, color=colors2, alpha=0.85, edgecolor="white")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
                 f"{v:.3f}%", ha="center", fontsize=8, color=C["white"], fontweight="bold")
    ax2.set_title(f"Max Loss Estimate at {cl*100:.0f}% Confidence by Method")
    ax2.set_ylabel("Worst-Day Loss (%)")
    _callout(ax2,
        f"Kurtosis: {stats_r['kurtosis']:.1f} (Normal=3)\n"
        "High kurtosis → fat tails →\nt-dist is more realistic than Normal.\n"
        "Gap Normal vs t-dist = tail underestimation risk.",
        xy=(0.05, max(vals) * 0.55), fontsize=7)
 
    # ── Panel 3: Dollar impact card ───────────────────────────────────────────
    ax3.axis("off")
    rows = [
        ("Investment", f"${investment:,.0f}", C["white"]),
        ("─────────────────────", "", C["grid"]),
        (f"Historical VaR {cl*100:.0f}%", f"-${abs(r['historical_var_dollar']):,.2f}", C["red"]),
        ("Historical CVaR", f"-${abs(r['historical_cvar_dollar']):,.2f}", C["purple"]),
        ("─────────────────────", "", C["grid"]),
        ("Parametric VaR (Normal)", f"-${abs(r['norm_var_dollar']):,.2f}", C["yellow"]),
        ("Parametric VaR (t-dist)", f"-${abs(r['t_var_dollar']):,.2f}", C["orange"]),
        ("─────────────────────", "", C["grid"]),
        ("Monte Carlo VaR", f"-${abs(r['mc_var_dollar']):,.2f}", C["primary"]),
        ("Monte Carlo CVaR", f"-${abs(r['mc_cvar_dollar']):,.2f}", C["purple"]),
    ]
    for i, (lbl, val, color) in enumerate(rows):
        y = 0.97 - i * 0.095
        ax3.text(0.02, y, lbl, transform=ax3.transAxes,
                 fontsize=8, color=C["muted"], fontweight="bold")
        ax3.text(0.98, y, val, transform=ax3.transAxes,
                 fontsize=9, color=color, ha="right", fontweight="bold")
    ax3.set_title(f"Dollar Risk at {cl*100:.0f}% Confidence | ${investment:,.0f} Invested")
 
    # ── Panel 4: MC P&L histogram ─────────────────────────────────────────────
    ax4.hist(mc_pnl, bins=80, color=C["blue"], edgecolor="none", alpha=0.7)
    var_dollar = mc_var * investment
    ax4.axvline(var_dollar, color=C["red"], linewidth=2, linestyle="--",
                label=f"MC VaR: -${abs(var_dollar):,.0f}")
    ax4.set_title("Monte Carlo P&L Distribution (10,000 Simulations)")
    ax4.set_xlabel("1-Day P&L ($)")
    ax4.set_ylabel("Frequency")
    ax4.legend(fontsize=8, facecolor=C["panel"], labelcolor=C["white"])
 
    # ── Panel 5: Q-Q plot ─────────────────────────────────────────────────────
    qq_x = np.sort(returns)
    qq_y = stats.norm.ppf(np.linspace(0.001, 0.999, len(qq_x)))
    ax5.scatter(qq_y, qq_x, s=1, alpha=0.4, color=C["green"])
    m, b_int = np.polyfit(qq_y, qq_x, 1)
    ax5.plot(qq_y, m * qq_y + b_int, color=C["red"], linewidth=1.5, label="Perfect Normal fit")
    ax5.set_xlabel("Theoretical Quantiles (Normal)")
    ax5.set_ylabel("Actual Return Quantiles")
    ax5.set_title("Q-Q Plot — Are Returns Normally Distributed?")
    ax5.legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
    _callout(ax5,
        "Points curve AWAY from red line\nat tails = fat tails confirmed.\n"
        "Normal VaR underestimates tail risk.\n"
        "Use t-distribution or historical VaR.",
        xy=(qq_y.min() * 0.8, qq_x.max() * 0.5), fontsize=7)
 
    # ── Panel 6: Return stats summary ─────────────────────────────────────────
    ax6.axis("off")
    stats_rows = [
        ("Return Statistics", "", C["primary"]),
        ("─────────────────────────", "", C["grid"]),
        ("Daily Mean Return", f"{stats_r['mean_daily']:.4f}%", C["white"]),
        ("Daily Std Dev", f"{stats_r['std_daily']:.4f}%", C["white"]),
        ("Kurtosis (Normal=3)", f"{stats_r['kurtosis']:.2f}", C["red"] if stats_r['kurtosis'] > 5 else C["green"]),
        ("Skewness (Normal=0)", f"{stats_r['skewness']:.2f}", C["white"]),
        ("Fitted t-dist DoF", f"{stats_r['fitted_t_dof']:.1f}", C["yellow"]),
        ("Observations", f"{stats_r['n_observations']:,}", C["white"]),
    ]
    for i, (lbl, val, color) in enumerate(stats_rows):
        y = 0.97 - i * 0.11
        ax6.text(0.02, y, lbl, transform=ax6.transAxes,
                 fontsize=8, color=C["muted"], fontweight="bold")
        ax6.text(0.98, y, val, transform=ax6.transAxes,
                 fontsize=9, color=color, ha="right", fontweight="bold")
    ax6.set_title(f"Return Statistics — {asset_label}")
 
    fig.suptitle(
        f"Full VaR Dashboard — {asset_label} | ${investment:,.0f} | {cl*100:.0f}% Confidence",
        fontsize=13, color=C["primary"], fontweight="bold")
    return _fig_to_b64(fig)
 
 
def chart_tick_data_overview(df_btc: pd.DataFrame, df_rvn: pd.DataFrame) -> str:
    """
    4-panel tick data overview: BTC price+volume, return distribution,
    RVN buyer vs seller, inter-trade intervals.
    """
    fig = plt.figure(figsize=(17, 10), facecolor=C["bg"])
    gs = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    _style(fig, [ax1, ax2, ax3, ax4])
 
    # BTC price scatter
    ax1.scatter(df_btc.index, df_btc["price"], s=0.003, alpha=0.4, color=C["primary"])
    ax1.set_title("BTC/USDT — Every Trade (Tick-by-Tick)")
    ax1.set_ylabel("Price ($)")
    ax1b = ax1.twinx(); ax1b.set_facecolor(C["panel"])
    roll_vol = df_btc["volume"].rolling(5000).sum()
    ax1b.plot(df_btc.index, roll_vol, color=C["green"], linewidth=0.5, alpha=0.4,
              label="Rolling Volume (5k)")
    ax1b.set_ylabel("Rolling Volume", color=C["green"])
    _callout(ax1, "Each dot = one trade.\nDense bands = high activity periods.",
             xy=(df_btc.index[50], float(df_btc["price"].quantile(0.02))), fontsize=7)
 
    # Return distribution raw
    ret_btc = df_btc["price"].pct_change().dropna()
    ax2.hist(ret_btc, bins=200, color=C["blue"], edgecolor="none", alpha=0.7, log=True)
    ax2.set_title("Tick Return Distribution (Log Y-axis)\nFat Tails Visible")
    ax2.set_xlabel("Tick-level Return")
    ax2.set_ylabel("Frequency (log scale)")
    kurtosis_val = round(float(ret_btc.kurt()), 1)
    _callout(ax2,
        f"Kurtosis: {kurtosis_val}  (Normal = 3)\n"
        "Fat tails mean extreme price moves\nhappen far more than expected.\n"
        "This is why Normal VaR fails for crypto.",
        xy=(ret_btc.quantile(0.98), 1), fontsize=7)
 
    # RVN buyer vs seller slice
    try:
        mid = len(df_rvn) // 2
        slc = df_rvn.iloc[mid:mid + 5000]
        buyers = slc[~slc["is_buyer_maker"]]
        sellers = slc[slc["is_buyer_maker"]]
        ax3.scatter(buyers.index, buyers["price"], color=C["green"],
                    s=2, alpha=0.7, label="Buyer Taker (demand)")
        ax3.scatter(sellers.index, sellers["price"], color=C["red"],
                    s=2, alpha=0.7, label="Seller Taker (supply)")
        ax3.set_title("RVN/USDT — Who Initiates Each Trade?")
        ax3.set_ylabel("Price (USDT)")
        ax3.set_xlabel("Time")
        ax3.legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
        _callout(ax3,
            "Green = buyer was aggressive (lifted the ask).\n"
            "Red = seller was aggressive (hit the bid).\n"
            "When green dominates, price tends to rise.\n"
            "OFI tracks this imbalance over time.",
            xy=(buyers.index[0] if len(buyers) > 0 else slc.index[0],
                float(slc["price"].min())), fontsize=7)
    except Exception as e:
        ax3.text(0.5, 0.5, f"RVN slice error: {e}", ha="center", transform=ax3.transAxes, color="white")
 
    # Inter-trade intervals
    intervals = df_btc["UNIX_time"].diff().dropna()
    ax4.hist(intervals[intervals > 0], bins=100, color=C["purple"],
             edgecolor="none", alpha=0.8, log=True)
    ax4.set_title("Time Between Trades (BTC)\nSeconds Between Consecutive Ticks")
    ax4.set_xlabel("Seconds")
    ax4.set_ylabel("Frequency (log)")
    median_int = float(intervals.median())
    ax4.axvline(median_int, color=C["yellow"], linewidth=1.5, linestyle="--",
                label=f"Median: {median_int:.1f}s")
    ax4.legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
    _callout(ax4,
        f"Median inter-trade time: {median_int:.1f}s\n"
        "Many 0-second intervals = split transactions\n"
        "(one large order split into smaller fills).\n"
        "These must be aggregated before analysis.",
        xy=(intervals.quantile(0.8), 10), fontsize=7)
 
    fig.suptitle("Tick Data — The Raw Heartbeat of Financial Markets (Lesson 3)",
                 fontsize=13, color=C["primary"], fontweight="bold")
    return _fig_to_b64(fig)
 
 
def chart_tick_cleaning_comparison(df_btc_raw: pd.DataFrame) -> str:
    """
    3×2 grid showing raw vs aggregated distributions for BTC tick data.
    Exactly mirrors Lesson 3 Figure 2 & 3 combined, with deep annotations.
    """
    df_clean = clean_btc_splits(df_btc_raw)
    intervals_raw = df_btc_raw["UNIX_time"].diff().dropna()
    ret_raw = df_btc_raw["price"].pct_change().dropna()
    intervals_clean = df_clean["UNIX_time"].diff().dropna()
    ret_clean = df_clean["price"].pct_change().dropna()
 
    fig = plt.figure(figsize=(17, 9), facecolor=C["bg"])
    gs = gridspec.GridSpec(2, 3, hspace=0.5, wspace=0.35)
    axes_raw = [fig.add_subplot(gs[0, i]) for i in range(3)]
    axes_cln = [fig.add_subplot(gs[1, i]) for i in range(3)]
    _style(fig, axes_raw + axes_cln)
 
    def hist_panel(ax, data, title, color, log_y=False):
        ax.hist(data.dropna(), bins=80, color=color, edgecolor="none", alpha=0.8,
                log=log_y)
        ax.set_title(title, fontsize=9)
 
    hist_panel(axes_raw[0], intervals_raw, "Intervals (Raw)", C["blue"], log_y=True)
    hist_panel(axes_raw[1], ret_raw, "Returns (Raw)", C["white"], log_y=False)
    hist_panel(axes_raw[2], df_btc_raw["volume"], "Volume (Raw)", C["green"], log_y=True)
    hist_panel(axes_cln[0], intervals_clean, "Intervals (After Aggregation)", C["blue"], log_y=True)
    hist_panel(axes_cln[1], ret_clean, "Returns (After Aggregation)", C["white"])
    hist_panel(axes_cln[2], df_clean["volume"], "Volume (After Aggregation)", C["green"], log_y=True)
 
    n_before = len(df_btc_raw); n_after = len(df_clean)
    pct_dup = round((n_before - n_after) / n_before * 100, 1)
 
    _callout(axes_raw[0],
        f"Raw: {n_before:,} ticks\nMany 0-second intervals = split transactions",
        xy=(1, 100), fontsize=7)
    _callout(axes_cln[0],
        f"After: {n_after:,} ticks (-{pct_dup}%)\nSplit transactions merged via VWAP",
        xy=(1, 10), fontsize=7)
    _callout(axes_raw[1],
        f"Kurtosis raw: {ret_raw.kurt():.1f}\nMany identical-price consecutive trades",
        xy=(ret_raw.quantile(0.95), 500), fontsize=7)
    _callout(axes_cln[1],
        f"Kurtosis clean: {ret_clean.kurt():.1f}\nReturns more meaningful after merging",
        xy=(ret_clean.quantile(0.95), 50), fontsize=7)
 
    fig.text(0.5, 0.98, "RAW TICK DATA", ha="center", color=C["red"],
             fontsize=11, fontweight="bold")
    fig.text(0.5, 0.49, "AFTER SPLIT-TRANSACTION AGGREGATION (VWAP)", ha="center",
             color=C["green"], fontsize=11, fontweight="bold")
    fig.suptitle("Tick Data Cleaning Pipeline — Why Raw Data Cannot Be Used Directly",
                 fontsize=13, color=C["primary"], fontweight="bold", y=1.02)
    return _fig_to_b64(fig)
 
 
def chart_ofi_vs_price(ofi_result: dict, asset_label: str = "Asset") -> str:
    """
    2-panel: OFI vs price over ticks, and rolling OFI correlation.
    """
    ofi = ofi_result["ofi_series"]
    prices = ofi_result["price_series"]
    corr = ofi_result["pearson_corr_ofi_price"]
 
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), facecolor=C["bg"],
                              gridspec_kw={"height_ratios": [2, 1]})
    _style(fig, axes)
 
    # OFI vs price
    x = np.arange(len(ofi))
    axes[0].plot(x, ofi.values, color=C["red"], alpha=0.7, linewidth=0.8,
                 label="Cumulative OFI (net buying − selling volume)")
    axes[0].set_ylabel("Cumulative OFI", color=C["red"])
    ax0b = axes[0].twinx(); ax0b.set_facecolor(C["panel"])
    ax0b.plot(x, prices.values, color=C["primary"], linewidth=0.8, alpha=0.7, label="Price")
    ax0b.set_ylabel("Price", color=C["primary"])
    axes[0].set_title(f"{asset_label} — Order Flow Imbalance vs Price")
    axes[0].legend(loc="upper left", fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
    ax0b.legend(loc="upper right", fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
 
    _callout(axes[0],
        f"Pearson correlation OFI vs Price: {corr:.4f}\n\n"
        "Theory: more buyers than sellers → price rises.\n"
        f"Reality: {corr:.4f} {'confirms theory.' if corr > 0.3 else 'contradicts theory — market microstructure effects.'}\n\n"
        "Possible explanations for weak/negative correlation:\n"
        "• Large sell orders overwhelm many small buy orders\n"
        "• Market makers absorb buying while price falls\n"
        "• OFI-price relationship varies across time scales",
        xy=(x.max() * 0.02, float(ofi.max()) * 0.6), fontsize=7)
 
    # Rolling correlation
    window = min(200, len(ofi) // 10)
    rolling_corr = pd.Series(ofi.values).rolling(window).corr(pd.Series(prices.values))
    axes[1].plot(x, rolling_corr, color=C["yellow"], linewidth=0.8,
                 label=f"Rolling {window}-tick correlation")
    axes[1].axhline(0, color=C["grid"], linewidth=0.5, linestyle="--")
    axes[1].axhline(corr, color=C["red"], linewidth=1, linestyle="--",
                    label=f"Global correlation: {corr:.3f}")
    axes[1].set_ylabel("Rolling OFI-Price Correlation")
    axes[1].set_xlabel("Tick Number")
    axes[1].set_title(f"Rolling {window}-tick OFI-Price Correlation — Does It Stay Stable?")
    axes[1].legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
    axes[1].set_ylim(-1.05, 1.05)
 
    fig.suptitle("Order Flow Imbalance — Does Buying Pressure Drive Price?",
                 fontsize=13, color=C["primary"], fontweight="bold")
    return _fig_to_b64(fig)
 
 
def chart_ohlcv_from_ticks(ohlcv: pd.DataFrame, vol_estimator: pd.Series,
                            asset_label: str = "Asset") -> str:
    """
    3-panel: candlestick-style OHLCV, volume bars, realised volatility.
    """
    fig = plt.figure(figsize=(16, 10), facecolor=C["bg"])
    gs = gridspec.GridSpec(3, 1, hspace=0.35, height_ratios=[3, 1, 1.5])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    _style(fig, [ax1, ax2, ax3])
 
    # Candlestick (bar-style)
    x = np.arange(len(ohlcv))
    up = ohlcv["Close"] >= ohlcv["Open"]
    for i in range(len(ohlcv)):
        c = C["green"] if up.iloc[i] else C["red"]
        ax1.bar(x[i], ohlcv["High"].iloc[i] - ohlcv["Low"].iloc[i],
                bottom=ohlcv["Low"].iloc[i], width=0.3, color=C["muted"], alpha=0.5)
        ax1.bar(x[i],
                abs(ohlcv["Close"].iloc[i] - ohlcv["Open"].iloc[i]),
                bottom=min(ohlcv["Close"].iloc[i], ohlcv["Open"].iloc[i]),
                width=0.85, color=c, alpha=0.85)
 
    ax1.plot(x, ohlcv["VWAP"], color=C["yellow"], linewidth=0.8, alpha=0.8,
             label="VWAP", zorder=5)
    ax1.set_title(f"{asset_label} — OHLCV Bars Built from Tick Data")
    ax1.set_ylabel("Price")
    ax1.legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
    _callout(ax1,
        "Green bar = closed higher (buying dominated).\n"
        "Red bar = closed lower (selling dominated).\n"
        "Wicks = high/low range within the bar.\n"
        "VWAP = volume-weighted average price.",
        xy=(1, float(ohlcv["Low"].min())), fontsize=7)
 
    # Volume
    vol_cols = [C["green"] if up.iloc[i] else C["red"] for i in range(len(ohlcv))]
    ax2.bar(x, ohlcv["Volume"], color=vol_cols, alpha=0.7)
    ax2.set_ylabel("Volume")
 
    # Realised volatility
    vol_clean = vol_estimator.dropna()
    x_vol = np.arange(len(vol_clean))
    ax3.plot(x_vol, vol_clean * 100, color=C["purple"], linewidth=0.9,
             label="Parkinson Realised Vol (20-bar rolling, annualised)")
    ax3.fill_between(x_vol, 0, vol_clean * 100, alpha=0.2, color=C["purple"])
    ax3.set_ylabel("Annualised Vol (%)")
    ax3.set_xlabel("Bar Number")
    ax3.set_title("Realised Intraday Volatility — Parkinson High/Low Estimator")
    ax3.legend(fontsize=7, facecolor=C["panel"], labelcolor=C["white"])
    _callout(ax3,
        "Parkinson estimator uses High/Low range:\n"
        "σ = √(1/4ln2 · (ln(H/L))²)\n"
        "More efficient than close-to-close.\n"
        "Spikes = periods of high intraday uncertainty.",
        xy=(x_vol.max() * 0.05, float(vol_clean.max() * 100) * 0.7), fontsize=7)
 
    fig.suptitle(f"From Raw Ticks → OHLCV Bars → Realised Volatility | {asset_label}",
                 fontsize=13, color=C["primary"], fontweight="bold")
    return _fig_to_b64(fig)