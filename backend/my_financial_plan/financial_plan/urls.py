"""
urls.py – Fynnances: My Financial Plan
=======================================
URL routing for the My Financial Plan feature.
"""

from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import (
    UserProfileViewSet,
    RateAssumptionsViewSet,
    AssetAccountViewSet,
    DebtViewSet,
    PropertyViewSet,
    IncomeStreamViewSet,
    ExpenseItemViewSet,
    MoneyFlowViewSet,
    EstatePlanViewSet,
    LifeEventViewSet,
    PlanSummaryViewSet,
)

# Create router and register viewsets
router = DefaultRouter()
router.register(r'profile', UserProfileViewSet, basename='profile')
router.register(r'rates', RateAssumptionsViewSet, basename='rates')
router.register(r'asset-accounts', AssetAccountViewSet, basename='asset-accounts')
router.register(r'debts', DebtViewSet, basename='debts')
router.register(r'properties', PropertyViewSet, basename='properties')
router.register(r'income-streams', IncomeStreamViewSet, basename='income-streams')
router.register(r'expenses', ExpenseItemViewSet, basename='expenses')
router.register(r'money-flows', MoneyFlowViewSet, basename='money-flows')
router.register(r'estate-plan', EstatePlanViewSet, basename='estate-plan')
router.register(r'life-events', LifeEventViewSet, basename='life-events')
router.register(r'summary', PlanSummaryViewSet, basename='summary')

# URL patterns
urlpatterns = [
    path('', include(router.urls)),
]

# If this is included in a parent urlpatterns as:
# path('api/plan/', include('myapp.urls')),
# then the full routes will be:
#   GET    /api/plan/profile/
#   GET    /api/plan/rates/
#   GET    /api/plan/asset-accounts/
#   POST   /api/plan/asset-accounts/
#   GET    /api/plan/debts/
#   POST   /api/plan/debts/
#   GET    /api/plan/properties/
#   POST   /api/plan/properties/
#   GET    /api/plan/income-streams/
#   POST   /api/plan/income-streams/
#   GET    /api/plan/expenses/
#   POST   /api/plan/expenses/
#   GET    /api/plan/money-flows/
#   POST   /api/plan/money-flows/
#   GET    /api/plan/estate-plan/
#   PUT    /api/plan/estate-plan/
#   GET    /api/plan/life-events/
#   POST   /api/plan/life-events/
#   DELETE /api/plan/life-events/{id}/
#   GET    /api/plan/summary/
#   POST   /api/plan/summary/recompute/