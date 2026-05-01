"""
urls.py  -  Liquidity & Regulation module URL configuration
All routes under scenarios/financial_markets/liquidity_and_regulation/
"""

from django.urls import path
from .views.calc_views import (
    # ── Lesson 1: Securitization ─────────────────────────────────────────
    MortgagePaymentView,
    AmortizationScheduleView,
    UnderwaterMortgageView,
    FiveCsAnalysisView,
    MBSPoolComparisonView,
    MBSPoolAnalysisView,
    TrancheWaterfallView,
    PrepaymentRiskView,

    # ── Lesson 2: Valuation Challenges ───────────────────────────────────
    LGDView,
    ExpectedLossView,
    SubprimeRiskFlagsView,

    # ── Lesson 3: Credit Market & Liquidity ──────────────────────────────
    CreditSpreadView,
    ImpliedPDView,
    RequiredCreditSpreadView,
    RatingToPDView,
    CDSBreakevenView,
    BidAskSpreadView,
    AmihudIlliquidityView,
    FungibilityView,

    # ── Lesson 4: Leverage & Crisis ───────────────────────────────────────
    WealthEffectView,
    CreditPriceEffectView,
    DTICrisisSimulationView,
)

urlpatterns = [
    # ── Lesson 1: Securitization ─────────────────────────────────────────
    path('calc/mortgage-payment/',            MortgagePaymentView.as_view()),
    path('calc/amortization-schedule/',       AmortizationScheduleView.as_view()),
    path('calc/underwater-mortgage/',         UnderwaterMortgageView.as_view()),
    path('calc/five-cs-analysis/',            FiveCsAnalysisView.as_view()),
    path('calc/mbs-pool-comparison/',         MBSPoolComparisonView.as_view()),
    path('calc/mbs-pool-analysis/',           MBSPoolAnalysisView.as_view()),
    path('calc/tranche-waterfall/',           TrancheWaterfallView.as_view()),
    path('calc/prepayment-risk/',             PrepaymentRiskView.as_view()),

    # ── Lesson 2: Valuation Challenges ───────────────────────────────────
    path('calc/lgd/',                         LGDView.as_view()),
    path('calc/expected-loss/',               ExpectedLossView.as_view()),
    path('calc/subprime-risk-flags/',         SubprimeRiskFlagsView.as_view()),

    # ── Lesson 3: Credit Market & Liquidity ──────────────────────────────
    path('calc/credit-spread/',               CreditSpreadView.as_view()),
    path('calc/implied-pd/',                  ImpliedPDView.as_view()),
    path('calc/required-credit-spread/',      RequiredCreditSpreadView.as_view()),
    path('calc/rating-to-pd/',                RatingToPDView.as_view()),
    path('calc/cds-breakeven/',               CDSBreakevenView.as_view()),
    path('calc/bid-ask-spread/',              BidAskSpreadView.as_view()),
    path('calc/amihud-illiquidity/',          AmihudIlliquidityView.as_view()),
    path('calc/fungibility/',                 FungibilityView.as_view()),

    # ── Lesson 4: Leverage & Crisis ───────────────────────────────────────
    path('calc/wealth-effect/',               WealthEffectView.as_view()),
    path('calc/credit-price-effect/',         CreditPriceEffectView.as_view()),
    path('calc/dti-crisis-simulation/',       DTICrisisSimulationView.as_view()),
]