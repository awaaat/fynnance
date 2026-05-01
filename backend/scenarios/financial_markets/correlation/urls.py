"""
urls.py – Correlation module URL configuration
All routes under scenarios/correlation/
Covers M3 Lessons 1, 2, 3 & 4:
  - Lesson 1: Portfolio Returns and Standard Deviations
  - Lesson 2: Correlation (Pearson, Spearman, Kendall)
  - Lesson 3: Exchange-Traded Funds (ETFs)
  - Lesson 4: Volatility and Correlations in Market Stress
"""

from django.urls import path
from .views.calc_views import (
    # ── Lesson 1 – Portfolio Returns and Standard Deviations ─────────────
    PortfolioExpectedReturnView,
    ReturnContributionView,
    PortfolioVarianceView,
    PortfolioStdDevView,
    DiversificationBenefitView,
    SharpeRatioView,
    PortfolioComparisonView,
    # ── Lesson 2 – Correlation Analysis ──────────────────────────────────
    PearsonCorrelationView,
    SpearmanCorrelationView,
    SpearmanDetailedView,
    KendallCorrelationView,
    KendallDetailedView,
    CorrelationComparisonView,
    # ── Lesson 3 – Exchange-Traded Funds (ETFs) ───────────────────────────
    ETFAnalysisView,
    # ── Lesson 4 – Volatility and Correlations in Market Stress ──────────
    MarketStressView,
    CorrelationMatrixView,
    CorrelationMatrixInterpretView,
    RealWorldScenariosView,
    MarketCrashScenarioView,
)

urlpatterns = [
    # ── Lesson 1: Portfolio Returns and Standard Deviations ──────────────
    path('calc/portfolio-expected-return/',     PortfolioExpectedReturnView.as_view()),
    path('calc/return-contribution/',           ReturnContributionView.as_view()),
    path('calc/portfolio-variance/',            PortfolioVarianceView.as_view()),
    path('calc/portfolio-std-dev/',             PortfolioStdDevView.as_view()),
    path('calc/diversification-benefit/',       DiversificationBenefitView.as_view()),
    path('calc/sharpe-ratio/',                  SharpeRatioView.as_view()),
    path('calc/portfolio-comparison/',          PortfolioComparisonView.as_view()),

    # ── Lesson 2: Correlation Analysis ───────────────────────────────────
    path('calc/pearson-correlation/',           PearsonCorrelationView.as_view()),
    path('calc/spearman-correlation/',          SpearmanCorrelationView.as_view()),
    path('calc/spearman-detailed/',             SpearmanDetailedView.as_view()),
    path('calc/kendall-correlation/',           KendallCorrelationView.as_view()),
    path('calc/kendall-detailed/',              KendallDetailedView.as_view()),
    path('calc/correlation-comparison/',        CorrelationComparisonView.as_view()),

    # ── Lesson 3: Exchange-Traded Funds (ETFs) ───────────────────────────
    path('calc/etf-analysis/',                  ETFAnalysisView.as_view()),

    # ── Lesson 4: Volatility and Correlations in Market Stress ───────────
    path('calc/market-stress/',                 MarketStressView.as_view()),
    path('calc/correlation-matrix/',            CorrelationMatrixView.as_view()),
    path('calc/correlation-matrix/interpret/',  CorrelationMatrixInterpretView.as_view()),
    path('calc/real-world-scenarios/',          RealWorldScenariosView.as_view()),
    path('calc/market-crash-scenario/',         MarketCrashScenarioView.as_view()),
]