"""
urls.py – Returns & Volatility module URL configuration
All routes under scenarios/financial_markets/returns_and_volatility/
"""

from django.urls import path
from .calc_views import (
    # ── Lesson 1 – Stocks & Cryptocurrencies ─────────────────────────────
    StockArithmeticReturnView,
    StockLogReturnView,
    CumulativeReturnView,
    AnnualiseReturnView,
    DeannualiseReturnView,
    HoldingPeriodReturnView,
    GordonGrowthModelView,
    MultistageGGMView,
    HModelView,
    # ── Lesson 2 – Types of Stocks ────────────────────────────────────────
    MarketCapView,
    ShareSplitView,
    DividendYieldView,
    # ── Lesson 3 – Measuring Performance ─────────────────────────────────
    ReturnStatisticsView,
    PriceRangeVolatilityView,
    CoefficientOfVariationView,
    SharpeRatioView,
    CompareAssetsView,
    # ── Lesson 4 – Modelling Performance ─────────────────────────────────
    SkewnessView,
    KurtosisView,
    DistributionProfileView,
    LognormalPathView,
)

urlpatterns = [
    # ── Lesson 1 ──────────────────────────────────────────────────────────
    path('calc/stock-return/',             StockArithmeticReturnView.as_view()),
    path('calc/log-return/',               StockLogReturnView.as_view()),
    path('calc/cumulative-return/',        CumulativeReturnView.as_view()),
    path('calc/annualise-return/',         AnnualiseReturnView.as_view()),
    path('calc/deannualise-return/',       DeannualiseReturnView.as_view()),
    path('calc/holding-period-return/',    HoldingPeriodReturnView.as_view()),
    path('calc/gordon-growth-model/',      GordonGrowthModelView.as_view()),
    path('calc/multistage-ggm/',           MultistageGGMView.as_view()),
    path('calc/h-model/',                  HModelView.as_view()),

    # ── Lesson 2 ──────────────────────────────────────────────────────────
    path('calc/market-cap/',               MarketCapView.as_view()),
    path('calc/share-split/',              ShareSplitView.as_view()),
    path('calc/dividend-yield/',           DividendYieldView.as_view()),

    # ── Lesson 3 ──────────────────────────────────────────────────────────
    path('calc/return-statistics/',        ReturnStatisticsView.as_view()),
    path('calc/price-range-volatility/',   PriceRangeVolatilityView.as_view()),
    path('calc/coefficient-of-variation/', CoefficientOfVariationView.as_view()),
    path('calc/sharpe-ratio/',             SharpeRatioView.as_view()),
    path('calc/compare-assets/',           CompareAssetsView.as_view()),

    # ── Lesson 4 ──────────────────────────────────────────────────────────
    path('calc/skewness/',                 SkewnessView.as_view()),
    path('calc/kurtosis/',                 KurtosisView.as_view()),
    path('calc/distribution-profile/',     DistributionProfileView.as_view()),
    path('calc/lognormal-path/',           LognormalPathView.as_view()),
]