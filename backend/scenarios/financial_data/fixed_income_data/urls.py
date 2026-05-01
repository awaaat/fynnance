"""
urls.py  -  Financial Data M1 module URL configuration
All routes under scenarios/financial_data/
"""

from django.urls import path
from .views.calc_views import (
    # ── Lesson 1: Data Quality & Best Practices ───────────────────────────
    DataQualityAssessmentView,
    DataTypeClassificationView,
    SecurityIdentifierView,
    TimezoneAlignmentView,
    SurvivorshipBiasView,
    FiveVsAnalysisView,

    # ── Lesson 2: Yield Curve Analysis ───────────────────────────────────
    YieldCurveClassificationView,
    YieldCurveSlopeDynamicsView,
    YieldVolatilityView,

    # ── Lesson 3: Yield Curve Fitting ─────────────────────────────────────
    NelsonSiegelFitView,
    NelsonSiegelPredictView,
    CubicSplineFitView,
    RungePhenomenonView,
    BondPricingFromCurveView,

    # ── Lesson 4: Bivariate Analysis, PCA & VaR ──────────────────────────
    CovarianceMatrixView,
    CorrelationMatrixView,
    StandardizeDataView,
    PCAView,
    ValueAtRiskView,
)

urlpatterns = [
    # ── Lesson 1 ─────────────────────────────────────────────────────────
    path('calc/data-quality/',              DataQualityAssessmentView.as_view()),
    path('calc/data-type/',                 DataTypeClassificationView.as_view()),
    path('calc/security-identifier/',       SecurityIdentifierView.as_view()),
    path('calc/timezone-alignment/',        TimezoneAlignmentView.as_view()),
    path('calc/survivorship-bias/',         SurvivorshipBiasView.as_view()),
    path('calc/five-vs/',                   FiveVsAnalysisView.as_view()),

    # ── Lesson 2 ─────────────────────────────────────────────────────────
    path('calc/yield-curve-classify/',      YieldCurveClassificationView.as_view()),
    path('calc/yield-curve-slope/',         YieldCurveSlopeDynamicsView.as_view()),
    path('calc/yield-volatility/',          YieldVolatilityView.as_view()),

    # ── Lesson 3 ─────────────────────────────────────────────────────────
    path('calc/nelson-siegel-fit/',         NelsonSiegelFitView.as_view()),
    path('calc/nelson-siegel-predict/',     NelsonSiegelPredictView.as_view()),
    path('calc/cubic-spline-fit/',          CubicSplineFitView.as_view()),
    path('calc/runge-phenomenon/',          RungePhenomenonView.as_view()),
    path('calc/bond-price-from-curve/',     BondPricingFromCurveView.as_view()),

    # ── Lesson 4 ─────────────────────────────────────────────────────────
    path('calc/covariance-matrix/',         CovarianceMatrixView.as_view()),
    path('calc/correlation-matrix/',        CorrelationMatrixView.as_view()),
    path('calc/standardize-data/',          StandardizeDataView.as_view()),
    path('calc/pca/',                       PCAView.as_view()),
    path('calc/var/',                       ValueAtRiskView.as_view()),
]