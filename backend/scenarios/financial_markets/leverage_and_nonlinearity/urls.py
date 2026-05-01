"""
urls.py  -  Leverage & Non-linearity module URL configuration
All routes under scenarios/financial_markets/leverage_and_nonlinearity/
"""

from django.urls import path
from .views.calc_views import (
    # ── Lesson 1: Leverage ────────────────────────────────────────────────
    LeverageRatioView,
    LeveragedReturnView,
    MarginCallPriceView,
    LiquidationScenariosView,
    CostOfCarryView,
    MarginAccountSimulationView,

    # ── Lesson 2: Options ─────────────────────────────────────────────────
    OptionPricerView,
    OptionPayoffTableView,
    OptionGreeksView,
    DeltaProfileView,
    CoveredCallView,
    ProtectivePutView,
    StraddleAnalysisView,

    # ── Lesson 3: Non-linearity & Convexity ───────────────────────────────
    OptionNonlinearityView,
    BondConvexityView,
    GammaPnLView,

    # ── Lesson 4: Real-world Crises ───────────────────────────────────────
    LTCMCollapseView,
    ShortSqueezeView,
    CrisisTimelineView,
    PersonalLeverageHealthCheckView,
)

urlpatterns = [
    # ── Lesson 1 ─────────────────────────────────────────────────────────
    path('calc/leverage-ratio/',              LeverageRatioView.as_view()),
    path('calc/leveraged-return/',            LeveragedReturnView.as_view()),
    path('calc/margin-call-price/',           MarginCallPriceView.as_view()),
    path('calc/liquidation-scenarios/',       LiquidationScenariosView.as_view()),
    path('calc/cost-of-carry/',               CostOfCarryView.as_view()),
    path('calc/margin-account-simulation/',   MarginAccountSimulationView.as_view()),

    # ── Lesson 2 ─────────────────────────────────────────────────────────
    path('calc/option-pricer/',               OptionPricerView.as_view()),
    path('calc/option-payoff/',               OptionPayoffTableView.as_view()),
    path('calc/option-greeks/',               OptionGreeksView.as_view()),
    path('calc/delta-profile/',               DeltaProfileView.as_view()),
    path('calc/covered-call/',                CoveredCallView.as_view()),
    path('calc/protective-put/',              ProtectivePutView.as_view()),
    path('calc/straddle/',                    StraddleAnalysisView.as_view()),

    # ── Lesson 3 ─────────────────────────────────────────────────────────
    path('calc/option-nonlinearity/',         OptionNonlinearityView.as_view()),
    path('calc/bond-convexity/',              BondConvexityView.as_view()),
    path('calc/gamma-pnl/',                   GammaPnLView.as_view()),

    # ── Lesson 4 ─────────────────────────────────────────────────────────
    path('calc/ltcm-collapse/',               LTCMCollapseView.as_view()),
    path('calc/short-squeeze/',               ShortSqueezeView.as_view()),
    path('calc/crisis-timeline/',             CrisisTimelineView.as_view()),
    path('calc/personal-leverage-health/',    PersonalLeverageHealthCheckView.as_view()),
]