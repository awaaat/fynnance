"""
urls.py – Credit Risk & Financing module URL configuration
All routes under scenarios/financial_markets/credit_risk_and_financing/
"""

from django.urls import path
from .views.credit_risk_and_financing_views import (
    # ── Lesson 1 – Saving and Borrowing ──────────────────────────────────
    SimpleInterestView,
    CompoundInterestView,
    FutureValueView,
    PresentValueView,
    ImpliedRateView,
    ContinuousCompoundingView,
    TimeToDoubleView,
    CompoundingConversionView,
    ForwardRateView,
    FisherEquationView,
    RetirementView,
    SavingsVsBorrowingView,
    # ── Lesson 2 – Counterparties and Credit Risk ─────────────────────────
    DefaultLossView,
    CollateralCoverageView,
    CreditworthinessView,
    DebtCovenantView,
    # ── Lesson 3 – Buying and Selling Short ───────────────────────────────
    BondPriceAnnualView,
    BondPriceSemiAnnualView,
    YieldToMaturityView,
    ZeroCouponYieldView,
    CreditSpreadView,
    BidAskSpreadView,
    ShortSalePnLView,
    ShortInterestRatioView,
    ShortSqueezeView,
)

urlpatterns = [
    # ── Lesson 1 ────────────────────────────────────────────────────────
    path('calc/simple-interest/',          SimpleInterestView.as_view()),
    path('calc/compound-interest/',        CompoundInterestView.as_view()),
    path('calc/future-value/',             FutureValueView.as_view()),
    path('calc/present-value/',            PresentValueView.as_view()),
    path('calc/implied-rate/',             ImpliedRateView.as_view()),
    path('calc/continuous-compounding/',   ContinuousCompoundingView.as_view()),
    path('calc/time-to-double/',           TimeToDoubleView.as_view()),
    path('calc/compounding-conversion/',   CompoundingConversionView.as_view()),
    path('calc/forward-rate/',             ForwardRateView.as_view()),
    path('calc/fisher-equation/',          FisherEquationView.as_view()),
    path('calc/retirement/',               RetirementView.as_view()),
    path('calc/savings-vs-borrowing/',     SavingsVsBorrowingView.as_view()),

    # ── Lesson 2 ────────────────────────────────────────────────────────
    path('calc/default-loss/',             DefaultLossView.as_view()),
    path('calc/collateral-coverage/',      CollateralCoverageView.as_view()),
    path('calc/creditworthiness/',         CreditworthinessView.as_view()),
    path('calc/debt-covenant/',            DebtCovenantView.as_view()),

    # ── Lesson 3 ────────────────────────────────────────────────────────
    path('calc/bond-price/annual/',        BondPriceAnnualView.as_view()),
    path('calc/bond-price/semiannual/',    BondPriceSemiAnnualView.as_view()),
    path('calc/ytm/',                      YieldToMaturityView.as_view()),
    path('calc/zero-coupon-yield/',        ZeroCouponYieldView.as_view()),
    path('calc/credit-spread/',            CreditSpreadView.as_view()),
    path('calc/bid-ask-spread/',           BidAskSpreadView.as_view()),
    path('calc/short-sale-pnl/',           ShortSalePnLView.as_view()),
    path('calc/short-interest-ratio/',     ShortInterestRatioView.as_view()),
    path('calc/short-squeeze/',            ShortSqueezeView.as_view()),
]