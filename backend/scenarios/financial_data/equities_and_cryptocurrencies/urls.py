"""
urls.py  -  Equities and Cryptocurrencies module URL configuration
All routes under scenarios/financial_data/equities_and_cryptocurrencies/
"""

from django.urls import path
from .views.equities_and_cryptocurrencies_views import (
    # ── Lesson 1: Financial Asset Data ───────────────────────────────────
    SimpleReturnView,
    LogReturnView,
    AnnualizedReturnView,
    FutureValueProjectionView,
    InvestmentComparisonView,

    # ── Lesson 2: Return & Risk Analysis ─────────────────────────────────
    VarianceAndStdView,
    CorrelationCovarianceView,
    SharpeRatioView,
    SemivarianceView,
    NormalityTestView,
    StudentTFitView,

    # ── Lesson 3: Special Matrices ────────────────────────────────────────
    SymmetricMatrixCheckView,
    PositiveDefiniteCheckView,
    CholeskyFactorizationView,
    MonteCarloSimulationView,
    CovarianceToCorrelationView,
)

urlpatterns = [
    # ── Lesson 1 ─────────────────────────────────────────────────────────
    path('calc/simple-return/',             SimpleReturnView.as_view()),
    path('calc/log-return/',                LogReturnView.as_view()),
    path('calc/annualized-return/',         AnnualizedReturnView.as_view()),
    path('calc/future-value/',              FutureValueProjectionView.as_view()),
    path('calc/investment-comparison/',     InvestmentComparisonView.as_view()),

    # ── Lesson 2 ─────────────────────────────────────────────────────────
    path('calc/variance-std/',              VarianceAndStdView.as_view()),
    path('calc/correlation-covariance/',    CorrelationCovarianceView.as_view()),
    path('calc/sharpe-ratio/',              SharpeRatioView.as_view()),
    path('calc/semivariance/',              SemivarianceView.as_view()),
    path('calc/normality-test/',            NormalityTestView.as_view()),
    path('calc/student-t-fit/',             StudentTFitView.as_view()),

    # ── Lesson 3 ─────────────────────────────────────────────────────────
    path('calc/symmetric-check/',           SymmetricMatrixCheckView.as_view()),
    path('calc/positive-definite-check/',   PositiveDefiniteCheckView.as_view()),
    path('calc/cholesky/',                  CholeskyFactorizationView.as_view()),
    path('calc/monte-carlo/',               MonteCarloSimulationView.as_view()),
    path('calc/cov-to-corr/',               CovarianceToCorrelationView.as_view()),
]