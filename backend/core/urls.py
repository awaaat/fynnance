from django.urls import path, include
from django.contrib import admin

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/', include('users.urls')),
    path('api/scenarios/financial-markets/credit-risk-and-financing/',
         include('scenarios.financial_markets.credit_risk_and_financing.urls')),
    # Financial Plan module — all endpoints under /api/plan/
    path('api/plan/', include('my_financial_plan.financial_plan.urls')),
]