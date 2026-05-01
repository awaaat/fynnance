"""
urls.py
Financial Data Module 3: Working with Portfolios and Tick Data
URL routing for all 10 REST endpoints.
"""

from django.urls import path
from .portfolios_and_tick_data_views import (
    ReturnTypesAnalysisView,
    GeometricVsArithmeticView,
    PortfolioRiskReturnView,
    EfficientFrontierView,
    SharpeRatioView,
    VaRCVaRView,
    TickDataLoadCleanView,
    TickOFIAnalysisView,
    TickOHLCVResampleView,
)

app_name = "portfolios_and_tick_data"

urlpatterns = [
    # ── LESSON 1: Portfolio Returns and Variance ───────────────────────────
    
    # Analyse percent vs log returns, geometric vs arithmetic mean
    path(
        "lesson1/return-types/",
        ReturnTypesAnalysisView.as_view(),
        name="return_types_analysis",
    ),
    # Worked example: geometric vs arithmetic in practice
    path(
        "lesson1/geometric-vs-arithmetic/",
        GeometricVsArithmeticView.as_view(),
        name="geometric_vs_arithmetic",
    ),
    # Portfolio variance, correlation, marginal contribution
    path(
        "lesson1/portfolio-risk-return/",
        PortfolioRiskReturnView.as_view(),
        name="portfolio_risk_return",
    ),
    # Efficient frontier, tangency portfolio, CML
    path(
        "lesson1/efficient-frontier/",
        EfficientFrontierView.as_view(),
        name="efficient_frontier",
    ),
    
    # ── LESSON 2: Sharpe Ratio, VaR, CVaR ──────────────────────────────────
    
    # Annualised Sharpe and Sortino ratios
    path(
        "lesson2/sharpe-ratio/",
        SharpeRatioView.as_view(),
        name="sharpe_ratio",
    ),
    # VaR and CVaR: all four methods (historical, normal, t-dist, MC)
    path(
        "lesson2/var-cvar/",
        VaRCVaRView.as_view(),
        name="var_cvar",
    ),
    
    # ── LESSON 3: Tick Data ────────────────────────────────────────────────
    
    # Load, clean, and analyse raw tick data
    path(
        "lesson3/tick-data-load-clean/",
        TickDataLoadCleanView.as_view(),
        name="tick_data_load_clean",
    ),
    # Order Flow Imbalance analysis
    path(
        "lesson3/ofi-analysis/",
        TickOFIAnalysisView.as_view(),
        name="ofi_analysis",
    ),
    # Resample ticks to OHLCV bars, compute realised volatility
    path(
        "lesson3/ohlcv-resample/",
        TickOHLCVResampleView.as_view(),
        name="ohlcv_resample",
    ),
]