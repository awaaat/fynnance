from django.urls import path
from .geospatial_financial_views import (
    # ── Lesson 2: Satellite Imagery & Portfolio Processing ─────────────────
    UploadPortfolioView,
    ManualPortfolioView,
    JobStatusView,

    # ── Lesson 3: Climate Data & Geographically Weighted Regression ────────
    PortfolioRiskDashboardView,
    GWRCorrelationMapView,
    StressScenarioView,
)

urlpatterns = [
    # ── Lesson 2 ─────────────────────────────────────────────────────────
    path('calc/upload-portfolio/',          UploadPortfolioView.as_view()),
    path('calc/manual-portfolio/',          ManualPortfolioView.as_view()),
    path('calc/job-status/<str:job_id>/',   JobStatusView.as_view()),

    # ── Lesson 3 ─────────────────────────────────────────────────────────
    path('calc/portfolio-risk-dashboard/<str:job_id>/',   PortfolioRiskDashboardView.as_view()),
    path('calc/gwr-correlation-map/',                     GWRCorrelationMapView.as_view()),
    path('calc/stress-scenario/',                         StressScenarioView.as_view()),
]