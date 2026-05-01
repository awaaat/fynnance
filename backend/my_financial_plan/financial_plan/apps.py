from django.apps import AppConfig


class FinancialPlanConfig(AppConfig):
    # Must match the full Python import path from the project root.
    # Since manage.py lives in backend/ and the app is at
    # backend/my_financial_plan/financial_plan/, the dotted path is:
    name = 'my_financial_plan.financial_plan'
    label = 'financial_plan'   # short label used for DB table prefixes etc.
    verbose_name = 'My Financial Plan'