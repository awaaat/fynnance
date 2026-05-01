"""
serializers.py  –  Fynnances: My Financial Plan
"""

from rest_framework import serializers
from .models.models import (
    UserProfile, RateAssumptions, AssetAccount, Debt,
    Property, IncomeStream, ExpenseItem, MoneyFlow,
    EstatePlan, NetWorthProjection, PlanSectionCompletion, LifeEvent,
)


class UserProfileSerializer(serializers.ModelSerializer):
    current_age = serializers.SerializerMethodField()
    years_to_retirement = serializers.SerializerMethodField()
    years_in_retirement = serializers.SerializerMethodField()

    class Meta:
        model = UserProfile
        exclude = ['user']

    def get_current_age(self, obj):
        from datetime import date
        today = date.today()
        age = today.year - obj.birth_year
        if today.month < obj.birth_month:
            age -= 1
        return round(age + (today.month / 12), 1)

    def get_years_to_retirement(self, obj):
        current_age = self.get_current_age(obj)
        return max(0, round(float(obj.planned_retirement_age) - current_age, 1))

    def get_years_in_retirement(self, obj):
        return max(0, obj.longevity_age - float(obj.planned_retirement_age))


class RateAssumptionsSerializer(serializers.ModelSerializer):
    real_return_rate = serializers.SerializerMethodField()

    class Meta:
        model = RateAssumptions
        exclude = ['user']

    def get_real_return_rate(self, obj):
        """Fisher equation: real = (1+nominal)/(1+inflation) - 1"""
        nominal = float(obj.portfolio_return_rate) / 100
        inflation = float(obj.inflation_rate) / 100
        real = ((1 + nominal) / (1 + inflation) - 1) * 100
        return round(real, 2)


class AssetAccountSerializer(serializers.ModelSerializer):
    class Meta:
        model = AssetAccount
        exclude = ['user']


class DebtSerializer(serializers.ModelSerializer):
    monthly_interest = serializers.SerializerMethodField()
    payoff_year = serializers.SerializerMethodField()

    class Meta:
        model = Debt
        exclude = ['user']

    def get_monthly_interest(self, obj):
        return round(float(obj.current_balance) * float(obj.annual_interest_rate) / 100 / 12, 2)

    def get_payoff_year(self, obj):
        from datetime import date
        if obj.remaining_months:
            return date.today().year + (obj.remaining_months // 12)
        return None


class PropertySerializer(serializers.ModelSerializer):
    current_equity = serializers.SerializerMethodField()

    class Meta:
        model = Property
        exclude = ['user']

    def get_current_equity(self, obj):
        # Simplified: would subtract linked mortgage balance in production
        return float(obj.current_value) - float(obj.purchase_price) * 0.8


class IncomeStreamSerializer(serializers.ModelSerializer):
    annual_amount = serializers.SerializerMethodField()

    class Meta:
        model = IncomeStream
        exclude = ['user']

    def get_annual_amount(self, obj):
        if obj.frequency == 'monthly':
            return float(obj.amount) * 12
        elif obj.frequency == 'annual':
            return float(obj.amount)
        return float(obj.amount)


class ExpenseItemSerializer(serializers.ModelSerializer):
    annual_amount = serializers.SerializerMethodField()

    class Meta:
        model = ExpenseItem
        exclude = ['user']

    def get_annual_amount(self, obj):
        if obj.frequency == 'monthly':
            return float(obj.amount) * 12
        elif obj.frequency == 'annual':
            return float(obj.amount)
        return float(obj.amount)


class MoneyFlowSerializer(serializers.ModelSerializer):
    class Meta:
        model = MoneyFlow
        exclude = ['user']


class EstatePlanSerializer(serializers.ModelSerializer):
    completion_pct = serializers.SerializerMethodField()

    class Meta:
        model = EstatePlan
        exclude = ['user']

    def get_completion_pct(self, obj):
        fields = [obj.has_will, obj.has_trust, obj.has_power_of_attorney, obj.has_healthcare_directive]
        completed = sum(1 for f in fields if f)
        return round((completed / len(fields)) * 100)


class NetWorthProjectionSerializer(serializers.ModelSerializer):
    class Meta:
        model = NetWorthProjection
        exclude = ['user']


class PlanSectionCompletionSerializer(serializers.ModelSerializer):
    completion_pct = serializers.SerializerMethodField()
    label = serializers.SerializerMethodField()

    class Meta:
        model = PlanSectionCompletion
        fields = '__all__'

    def get_completion_pct(self, obj):
        return obj.completion_pct()

    def get_label(self, obj):
        return dict(PlanSectionCompletion.SECTIONS).get(obj.section_id, obj.section_id)


class LifeEventSerializer(serializers.ModelSerializer):
    class Meta:
        model = LifeEvent
        exclude = ['user']


# ─── Aggregate: Full Plan Summary ────────────────────────────────────────────

class PlanSummarySerializer(serializers.Serializer):
    """
    Single response aggregating all data needed for the Financial Overview page.
    """
    profile = UserProfileSerializer()
    rates = RateAssumptionsSerializer()
    section_completions = PlanSectionCompletionSerializer(many=True)
    projection = NetWorthProjectionSerializer()
    life_events = LifeEventSerializer(many=True)

    # Computed summary stats
    total_assets = serializers.DecimalField(max_digits=14, decimal_places=2)
    total_liabilities = serializers.DecimalField(max_digits=14, decimal_places=2)
    net_worth = serializers.DecimalField(max_digits=14, decimal_places=2)
    monthly_income = serializers.DecimalField(max_digits=12, decimal_places=2)
    monthly_expenses = serializers.DecimalField(max_digits=12, decimal_places=2)
    monthly_surplus = serializers.DecimalField(max_digits=12, decimal_places=2)
    plan_completion_pct = serializers.IntegerField()
    total_sections = serializers.IntegerField()
    completed_sections = serializers.IntegerField()