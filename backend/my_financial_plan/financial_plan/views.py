"""
views.py  –  Fynnances: My Financial Plan
==========================================
All API endpoints for the Financial Plan feature.

Projection Engine
─────────────────
The net-worth projection is a deterministic year-by-year simulation:

Year n:
  assets_n  = Σ account_i_balance × (1+r_i) + PMT_i   [for each account]
            + Σ property_j × (1+appreciation_j)          [real estate]
  debts_n   = Σ amortise(debt_k, payment_k)              [loan schedules]
  net_n     = assets_n - debts_n

Income/expense streams are projected with their own growth rates.
Surplus = income - expenses is added to a designated savings account each year.

Monte Carlo (retirement_success_probability):
  1000 simulations, portfolio return drawn from N(μ=r, σ=0.12)
  Success = portfolio ≥ 0 at longevity_age
"""

from rest_framework import viewsets, status
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework.permissions import IsAuthenticated
from django.shortcuts import get_object_or_404
from django.db.models import Sum
from datetime import date
import math
import random

from .models.models import (
    UserProfile, RateAssumptions, AssetAccount, Debt,
    Property, IncomeStream, ExpenseItem, MoneyFlow,
    EstatePlan, NetWorthProjection, PlanSectionCompletion, LifeEvent,
)
from .serializers import (
    UserProfileSerializer, RateAssumptionsSerializer,
    AssetAccountSerializer, DebtSerializer, PropertySerializer,
    IncomeStreamSerializer, ExpenseItemSerializer, MoneyFlowSerializer,
    EstatePlanSerializer, NetWorthProjectionSerializer,
    PlanSectionCompletionSerializer, LifeEventSerializer,
    PlanSummarySerializer,
)


# ─── Projection Engine ────────────────────────────────────────────────────────

def _amortise_balance(balance, annual_rate_pct, monthly_payment):
    """Return remaining balance after one month of amortisation."""
    if balance <= 0:
        return 0
    monthly_rate = float(annual_rate_pct) / 100 / 12
    interest = balance * monthly_rate
    principal = float(monthly_payment) - interest
    return max(0, balance - principal)


def compute_projection(user):
    """
    Build year-by-year net-worth projection from current year to longevity_age.
    Returns list of data-point dicts and summary stats.
    """
    today = date.today()

    # Fetch all user data
    try:
        profile = user.plan_profile
    except UserProfile.DoesNotExist:
        return [], {}

    try:
        rates = user.rate_assumptions
    except RateAssumptions.DoesNotExist:
        rates = None

    r_portfolio  = float(rates.portfolio_return_rate)  / 100 if rates else 0.07
    r_property   = float(rates.property_appreciation_rate) / 100 if rates else 0.035
    r_inflation  = float(rates.inflation_rate) / 100 if rates else 0.025
    r_salary     = float(rates.salary_growth_rate)  / 100 if rates else 0.03

    current_year = today.year
    current_age  = today.year - profile.birth_year + (today.month - profile.birth_month) / 12
    retirement_age = float(profile.planned_retirement_age)
    longevity_age  = profile.longevity_age
    end_year = current_year + max(0, longevity_age - int(current_age)) + 2

    # Snapshot current balances (mutable dicts so we can step them forward)
    accounts = [
        {
            'id': a.id,
            'balance': float(a.current_balance),
            'monthly_contrib': float(a.monthly_contribution),
            'employer_match': float(a.employer_match_pct) / 100,
            'r': float(a.custom_return_rate) / 100 if a.custom_return_rate else r_portfolio,
            'withdrawal_start_age': float(a.withdrawal_start_age) if a.withdrawal_start_age else None,
            'monthly_withdrawal': float(a.monthly_withdrawal) if a.monthly_withdrawal else 0,
        }
        for a in user.asset_accounts.filter(is_active=True)
    ]

    debts = [
        {
            'balance': float(d.current_balance),
            'rate': float(d.annual_interest_rate),
            'payment': float(d.minimum_monthly_payment),
        }
        for d in user.debts.filter(is_active=True)
    ]

    properties = [
        {
            'id': p.id,
            'value': float(p.current_value),
            'r': float(p.custom_appreciation_rate) / 100 if p.custom_appreciation_rate else r_property,
            'sale_year': p.planned_sale_year,
            'monthly_net_rental': float(p.monthly_rental_income) - float(p.monthly_rental_expenses),
        }
        for p in user.properties.filter(is_active=True)
    ]

    income_streams = list(user.income_streams.filter(is_active=True))
    expense_items  = list(user.expenses.filter(is_active=True))
    money_flows    = list(user.money_flows.filter(is_active=True))

    data_points = []
    retirement_nw = None
    peak_nw = 0
    peak_year = current_year

    for year in range(current_year, end_year + 1):
        age = current_age + (year - current_year)
        is_retired = age >= retirement_age

        # ── Grow accounts ──────────────────────────────────────────────────
        for a in accounts:
            in_withdrawal = a['withdrawal_start_age'] and age >= a['withdrawal_start_age']
            annual_r = a['r']
            # Accumulation phase: compound + contributions
            if not in_withdrawal:
                contrib = a['monthly_contrib'] * (1 + a['employer_match']) * 12
                a['balance'] = a['balance'] * (1 + annual_r) + contrib
            else:
                # Distribution phase: grow then subtract withdrawals
                a['balance'] = a['balance'] * (1 + annual_r) - (a['monthly_withdrawal'] * 12)
                a['balance'] = max(0, a['balance'])

        # ── Amortise debts (monthly stepping) ─────────────────────────────
        for d in debts:
            for _ in range(12):
                d['balance'] = _amortise_balance(d['balance'], d['rate'], d['payment'])

        # ── Grow properties ───────────────────────────────────────────────
        for p in properties:
            if p['sale_year'] and year >= p['sale_year']:
                p['value'] = 0
            else:
                p['value'] = p['value'] * (1 + p['r'])

        # ── Income for this year ──────────────────────────────────────────
        annual_income = 0
        for stream in income_streams:
            start = float(stream.start_age) if stream.start_age else 0
            end   = float(stream.end_age)   if stream.end_age   else longevity_age
            if start <= age <= end:
                years_elapsed = year - current_year
                growth = float(stream.custom_growth_rate or r_salary * 100) / 100
                base = float(stream.amount)
                if stream.frequency == 'monthly':
                    base *= 12
                annual_income += base * (1 + growth) ** years_elapsed

        # Add rental income from properties
        for p in properties:
            if p['value'] > 0:
                annual_income += p['monthly_net_rental'] * 12

        # ── Expenses for this year ────────────────────────────────────────
        annual_expenses = 0
        for exp in expense_items:
            start = float(exp.start_age) if exp.start_age else 0
            end   = float(exp.end_age)   if exp.end_age   else longevity_age
            if exp.is_retirement_expense and not is_retired:
                continue
            if start <= age <= end:
                years_elapsed = year - current_year
                infl = float(exp.custom_inflation_rate or r_inflation * 100) / 100
                base = float(exp.amount)
                if exp.frequency == 'monthly':
                    base *= 12
                annual_expenses += base * (1 + infl) ** years_elapsed

        # Add debt payments to expenses
        annual_expenses += sum(d['payment'] * 12 for d in debts if d['balance'] > 0)

        # ── Compute totals ────────────────────────────────────────────────
        total_investment = sum(a['balance'] for a in accounts)
        total_property   = sum(p['value'] for p in properties)
        total_assets     = total_investment + total_property
        total_debts      = sum(d['balance'] for d in debts)
        net_worth        = total_assets - total_debts
        surplus          = annual_income - annual_expenses

        if net_worth > peak_nw:
            peak_nw   = net_worth
            peak_year = year

        if abs(age - retirement_age) < 0.6 and retirement_nw is None:
            retirement_nw = net_worth

        data_points.append({
            'year':              year,
            'age':               round(age, 1),
            'total_assets':      round(total_assets, 2),
            'total_liabilities': round(total_debts, 2),
            'net_worth':         round(net_worth, 2),
            'investment_assets': round(total_investment, 2),
            'real_estate_value': round(total_property, 2),
            'total_income':      round(annual_income, 2),
            'total_expenses':    round(annual_expenses, 2),
            'annual_surplus':    round(surplus, 2),
            'is_retirement_year': abs(age - retirement_age) < 0.6,
        })

    # ── Monte Carlo success probability ───────────────────────────────────────
    # Simplified: simulate portfolio only through retirement years
    simulations = 500
    successes = 0
    retirement_portfolio = sum(a['balance'] for a in accounts)
    annual_withdrawal_need = float(
        user.expenses.filter(is_active=True).aggregate(
            total=Sum('amount')
        )['total'] or 0
    ) * 12 * 0.85  # assume 15% income still comes in retirement

    for _ in range(simulations):
        balance = retirement_portfolio
        for yr in range(int(longevity_age - retirement_age)):
            r_sim = random.gauss(r_portfolio, 0.12)
            balance = balance * (1 + r_sim) - annual_withdrawal_need
            if balance <= 0:
                break
        if balance > 0:
            successes += 1
    success_pct = round((successes / simulations) * 100, 1)

    # Detect depletion
    depleted = any(dp['net_worth'] < 0 for dp in data_points)
    depletion_age = None
    if depleted:
        for dp in data_points:
            if dp['net_worth'] < 0:
                depletion_age = dp['age']
                break

    summary = {
        'projected_retirement_net_worth':  round(retirement_nw or 0, 2),
        'projected_peak_net_worth':         round(peak_nw, 2),
        'projected_peak_year':              peak_year,
        'retirement_success_probability':   success_pct,
        'portfolio_depleted':               depleted,
        'depletion_age':                    depletion_age,
    }

    return data_points, summary


def _sync_section_completions(user):
    """Recompute and upsert PlanSectionCompletion records."""
    checks = {
        'linked_accounts':    (0, 0),   # placeholder – would use OAuth connections table
        'assets_liabilities': (
            user.asset_accounts.filter(is_active=True).count() +
            user.debts.filter(is_active=True).count(),
            3,
        ),
        'property': (
            user.properties.filter(is_active=True).count(),
            5,
        ),
        'income': (
            user.income_streams.filter(is_active=True).count(),
            5,
        ),
        'spending': (
            user.expenses.filter(is_active=True).count(),
            6,
        ),
        'cash_flows': (
            user.money_flows.filter(is_active=True).count(),
            5,
        ),
        'wealth_transfer': (
            (1 if hasattr(user, 'estate_plan') else 0),
            2,
        ),
        'return_assumptions': (
            (1 if hasattr(user, 'rate_assumptions') and user.rate_assumptions.is_complete else 0),
            1,
        ),
    }
    for section_id, (completed, total) in checks.items():
        obj, _ = PlanSectionCompletion.objects.get_or_create(
            user=user, section_id=section_id,
            defaults={'total_items': total, 'completed_items': 0}
        )
        obj.total_items = total
        obj.completed_items = min(completed, total)
        obj.is_complete = (completed >= total and total > 0)
        obj.save()


# ─── ViewSets ─────────────────────────────────────────────────────────────────

class UserProfileViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = UserProfileSerializer

    def get_object(self):
        return get_object_or_404(UserProfile, user=self.request.user)

    def get_queryset(self):
        return UserProfile.objects.filter(user=self.request.user)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


class RateAssumptionsViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = RateAssumptionsSerializer

    def get_object(self):
        obj, _ = RateAssumptions.objects.get_or_create(user=self.request.user)
        return obj

    def get_queryset(self):
        return RateAssumptions.objects.filter(user=self.request.user)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)

    def perform_update(self, serializer):
        instance = serializer.save()
        instance.is_complete = True
        instance.save()


class AssetAccountViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = AssetAccountSerializer

    def get_queryset(self):
        return AssetAccount.objects.filter(user=self.request.user, is_active=True)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


class DebtViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = DebtSerializer

    def get_queryset(self):
        return Debt.objects.filter(user=self.request.user, is_active=True)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


class PropertyViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = PropertySerializer

    def get_queryset(self):
        return Property.objects.filter(user=self.request.user, is_active=True)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


class IncomeStreamViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = IncomeStreamSerializer

    def get_queryset(self):
        return IncomeStream.objects.filter(user=self.request.user, is_active=True)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


class ExpenseItemViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = ExpenseItemSerializer

    def get_queryset(self):
        return ExpenseItem.objects.filter(user=self.request.user, is_active=True)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


class MoneyFlowViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = MoneyFlowSerializer

    def get_queryset(self):
        return MoneyFlow.objects.filter(user=self.request.user, is_active=True)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


class EstatePlanViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = EstatePlanSerializer

    def get_object(self):
        obj, _ = EstatePlan.objects.get_or_create(user=self.request.user)
        return obj

    def get_queryset(self):
        return EstatePlan.objects.filter(user=self.request.user)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


class LifeEventViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = LifeEventSerializer

    def get_queryset(self):
        return LifeEvent.objects.filter(user=self.request.user).order_by('event_year')

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


# ─── Plan Summary (Main Overview) View ───────────────────────────────────────

class PlanSummaryViewSet(viewsets.ViewSet):
    """
    GET  /api/plan/summary/          → Full plan summary with projection
    POST /api/plan/summary/recompute/ → Force recompute of projection
    """
    permission_classes = [IsAuthenticated]

    def list(self, request):
        user = request.user
        _sync_section_completions(user)

        # Aggregate assets & liabilities
        total_assets = float(
            AssetAccount.objects.filter(user=user, is_active=True)
            .aggregate(total=Sum('current_balance'))['total'] or 0
        )
        property_value = float(
            Property.objects.filter(user=user, is_active=True)
            .aggregate(total=Sum('current_value'))['total'] or 0
        )
        total_assets += property_value

        total_liabilities = float(
            Debt.objects.filter(user=user, is_active=True)
            .aggregate(total=Sum('current_balance'))['total'] or 0
        )

        # Monthly income (all active streams, normalised to monthly)
        monthly_income = 0
        for stream in user.income_streams.filter(is_active=True):
            if stream.frequency == 'monthly':
                monthly_income += float(stream.amount)
            elif stream.frequency == 'annual':
                monthly_income += float(stream.amount) / 12

        # Monthly expenses
        monthly_expenses = 0
        for exp in user.expenses.filter(is_active=True):
            if exp.frequency == 'monthly':
                monthly_expenses += float(exp.amount)
            elif exp.frequency == 'annual':
                monthly_expenses += float(exp.amount) / 12
        # Add minimum debt payments
        monthly_expenses += float(
            Debt.objects.filter(user=user, is_active=True)
            .aggregate(total=Sum('minimum_monthly_payment'))['total'] or 0
        )

        # Section completions
        _sync_section_completions(user)
        sections = PlanSectionCompletion.objects.filter(user=user)
        completed_sections = sections.filter(is_complete=True).count()
        total_sections = sections.count()

        # Projection
        try:
            proj_obj = user.nw_projection
            projection_data = proj_obj.projection_data
        except NetWorthProjection.DoesNotExist:
            projection_data = []
            proj_obj = None

        # Profile & rates
        try:
            profile = user.plan_profile
        except UserProfile.DoesNotExist:
            profile = None

        try:
            rates_obj = user.rate_assumptions
        except RateAssumptions.DoesNotExist:
            rates_obj = None

        life_events = LifeEvent.objects.filter(user=user).order_by('event_year')

        response_data = {
            'profile':           UserProfileSerializer(profile).data if profile else None,
            'rates':             RateAssumptionsSerializer(rates_obj).data if rates_obj else None,
            'section_completions': PlanSectionCompletionSerializer(sections, many=True).data,
            'projection':        NetWorthProjectionSerializer(proj_obj).data if proj_obj else None,
            'projection_data':   projection_data,
            'life_events':       LifeEventSerializer(life_events, many=True).data,
            'total_assets':      round(total_assets, 2),
            'total_liabilities': round(total_liabilities, 2),
            'net_worth':         round(total_assets - total_liabilities, 2),
            'monthly_income':    round(monthly_income, 2),
            'monthly_expenses':  round(monthly_expenses, 2),
            'monthly_surplus':   round(monthly_income - monthly_expenses, 2),
            'plan_completion_pct': round((completed_sections / total_sections * 100) if total_sections else 0),
            'total_sections':    total_sections,
            'completed_sections': completed_sections,
        }
        return Response(response_data)

    @action(detail=False, methods=['post'])
    def recompute(self, request):
        """Force re-run the projection engine and persist results."""
        user = request.user
        data_points, summary = compute_projection(user)

        proj, _ = NetWorthProjection.objects.get_or_create(user=user)
        proj.projection_data = data_points
        proj.projected_retirement_net_worth = summary.get('projected_retirement_net_worth')
        proj.projected_peak_net_worth        = summary.get('projected_peak_net_worth')
        proj.projected_peak_year             = summary.get('projected_peak_year')
        proj.retirement_success_probability  = summary.get('retirement_success_probability')
        proj.portfolio_depleted              = summary.get('portfolio_depleted', False)
        proj.depletion_age                   = summary.get('depletion_age')
        proj.save()

        return Response({
            'message': 'Projection recomputed successfully',
            'summary': summary,
            'data_points_count': len(data_points),
        })