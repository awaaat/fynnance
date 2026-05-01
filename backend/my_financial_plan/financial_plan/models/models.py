"""
models.py  –  Fynnances: My Financial Plan
============================================
All tables needed for the Financial Overview (Plan Summary) and future
plan sections.  Every model is tied to the Django User via FK so that
multiple users can have independent plans.

Mathematical foundations used
──────────────────────────────
• Net-worth projection    : FV = PV × (1+r)^n  (compound growth per asset class)
• Retirement corpus check : PV of annuity  PMT × [1-(1+r)^-n] / r
• Longevity survival curve: simplified Gompertz model (age 87 default)
• Savings-rate adequacy   : monthly_surplus / monthly_income
• Debt-to-income (DTI)    : total_monthly_debt_payments / gross_monthly_income
• Net-worth trajectory    : iterative year-by-year simulation stored as JSON
"""

from django.db import models
from django.contrib.auth import get_user_model
from django.core.validators import MinValueValidator, MaxValueValidator
import json

User = get_user_model()


# ─── 1. User Profile & Demographics ──────────────────────────────────────────

class UserProfile(models.Model):
    """
    Core personal details required for projection maths.
    birth_year + current_year → current age → years to retirement → FV horizon.
    """
    GENDER_CHOICES = [('M', 'Male'), ('F', 'Female'), ('O', 'Other')]
    MARITAL_CHOICES = [
        ('single', 'Single'),
        ('married', 'Married'),
        ('partnered', 'Partnered'),
        ('divorced', 'Divorced'),
        ('widowed', 'Widowed'),
    ]

    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='plan_profile')
    birth_year = models.PositiveIntegerField(help_text="Used to calculate current age and projection horizon")
    birth_month = models.PositiveIntegerField(default=1, validators=[MinValueValidator(1), MaxValueValidator(12)])
    gender = models.CharField(max_length=1, choices=GENDER_CHOICES, default='O')
    marital_status = models.CharField(max_length=12, choices=MARITAL_CHOICES, default='single')
    state_of_residence = models.CharField(max_length=64, blank=True)
    country = models.CharField(max_length=64, default='United States')

    # Retirement intent
    planned_retirement_age = models.DecimalField(
        max_digits=5, decimal_places=1, default=67.0,
        help_text="e.g. 67.0 means age 67 years 0 months"
    )
    planned_retirement_year = models.PositiveIntegerField(null=True, blank=True)

    # Longevity — used for annuity PV horizon
    longevity_age = models.PositiveIntegerField(
        default=87,
        help_text="Planning age (life expectancy upper bound).  Default 87 (US Social Security actuarial table median + buffer)"
    )

    # Partner / spouse (for joint plans)
    partner_birth_year = models.PositiveIntegerField(null=True, blank=True)
    partner_planned_retirement_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    partner_longevity_age = models.PositiveIntegerField(null=True, blank=True)

    plan_name = models.CharField(max_length=128, default='My Financial Plan')

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = 'User Profile'

    def __str__(self):
        return f"{self.user.email} – {self.plan_name}"


# ─── 2. Rate Assumptions ─────────────────────────────────────────────────────

class RateAssumptions(models.Model):
    """
    User-editable macroeconomic assumptions fed into every projection.

    Key rates (all in % per year, stored as Decimal):
    • portfolio_return_rate   : r in FV = PV(1+r)^n
    • inflation_rate          : deflates nominal values for real projections
    • real_return_rate        : ≈ (1+nominal)/(1+inflation) - 1  (Fisher)
    • social_security_cola    : COLA applied to SS benefit stream
    • property_appreciation   : r for real-estate FV
    • salary_growth_rate      : used to project future income
    """
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='rate_assumptions')

    # Portfolio / investment
    portfolio_return_rate = models.DecimalField(max_digits=5, decimal_places=2, default=7.00,
        help_text="Expected nominal annual return on investment portfolio (%)")
    bond_return_rate = models.DecimalField(max_digits=5, decimal_places=2, default=4.00)
    equity_return_rate = models.DecimalField(max_digits=5, decimal_places=2, default=9.00)

    # Macro
    inflation_rate = models.DecimalField(max_digits=5, decimal_places=2, default=2.50,
        help_text="General price inflation (%/yr).  Used to convert nominal→real.")
    social_security_cola = models.DecimalField(max_digits=5, decimal_places=2, default=2.00,
        help_text="Cost-of-living adjustment applied to Social Security benefit")

    # Real estate
    property_appreciation_rate = models.DecimalField(max_digits=5, decimal_places=2, default=3.50)

    # Income
    salary_growth_rate = models.DecimalField(max_digits=5, decimal_places=2, default=3.00)

    # Tax
    effective_income_tax_rate = models.DecimalField(max_digits=5, decimal_places=2, default=22.00)
    capital_gains_tax_rate = models.DecimalField(max_digits=5, decimal_places=2, default=15.00)

    is_complete = models.BooleanField(default=False)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = 'Rate Assumptions'

    def __str__(self):
        return f"{self.user.email} – Rates"


# ─── 3. Assets & Debts ───────────────────────────────────────────────────────

class AssetAccount(models.Model):
    """
    Any savings / investment / retirement account.

    Projection math per account:
      FV_account = balance × (1 + r_account)^n  + PMT × [(1+r)^n - 1] / r
    where PMT = monthly_contribution × 12.
    """
    ACCOUNT_TYPES = [
        ('checking',        'Checking Account'),
        ('savings',         'Savings Account'),
        ('brokerage',       'Brokerage / Taxable'),
        ('401k',            '401(k)'),
        ('roth_401k',       'Roth 401(k)'),
        ('ira',             'Traditional IRA'),
        ('roth_ira',        'Roth IRA'),
        ('403b',            '403(b)'),
        ('pension',         'Pension'),
        ('hsa',             'HSA'),
        ('529',             '529 Education'),
        ('crypto',          'Cryptocurrency'),
        ('other',           'Other'),
    ]
    OWNER_CHOICES = [('self', 'Me'), ('partner', 'Partner'), ('joint', 'Joint')]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='asset_accounts')
    name = models.CharField(max_length=128)
    account_type = models.CharField(max_length=24, choices=ACCOUNT_TYPES)
    owner = models.CharField(max_length=8, choices=OWNER_CHOICES, default='self')

    # Balances
    current_balance = models.DecimalField(max_digits=14, decimal_places=2, default=0)
    monthly_contribution = models.DecimalField(max_digits=10, decimal_places=2, default=0,
        help_text="Regular monthly contribution (PMT in FV formula)")
    employer_match_pct = models.DecimalField(max_digits=5, decimal_places=2, default=0,
        help_text="Employer match as % of contribution (for 401k-style accounts)")

    # Return override (if None, use RateAssumptions.portfolio_return_rate)
    custom_return_rate = models.DecimalField(max_digits=5, decimal_places=2, null=True, blank=True)

    # Withdrawal plan (retirement phase)
    withdrawal_start_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    monthly_withdrawal = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)

    institution = models.CharField(max_length=128, blank=True)
    notes = models.TextField(blank=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-current_balance']

    def __str__(self):
        return f"{self.user.email} – {self.name} ({self.account_type})"


class Debt(models.Model):
    """
    Liabilities.  Each debt reduces net worth and generates monthly cash outflow.

    Amortisation math:
      monthly_payment = P × r(1+r)^n / [(1+r)^n - 1]
    where r = annual_rate/12, n = remaining_months.
    """
    DEBT_TYPES = [
        ('mortgage',       'Mortgage'),
        ('home_equity',    'Home Equity Loan / HELOC'),
        ('auto',           'Auto Loan'),
        ('student',        'Student Loan'),
        ('credit_card',    'Credit Card'),
        ('personal',       'Personal Loan'),
        ('medical',        'Medical Debt'),
        ('business',       'Business Loan'),
        ('other',          'Other'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='debts')
    name = models.CharField(max_length=128)
    debt_type = models.CharField(max_length=16, choices=DEBT_TYPES)

    original_balance = models.DecimalField(max_digits=14, decimal_places=2)
    current_balance = models.DecimalField(max_digits=14, decimal_places=2)
    annual_interest_rate = models.DecimalField(max_digits=5, decimal_places=2,
        help_text="APR (%). Used for amortisation schedule.")
    minimum_monthly_payment = models.DecimalField(max_digits=10, decimal_places=2)
    remaining_months = models.PositiveIntegerField(null=True, blank=True)

    # For mortgage: link to property
    linked_property_id = models.PositiveIntegerField(null=True, blank=True)

    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-current_balance']

    def __str__(self):
        return f"{self.user.email} – {self.name}"


# ─── 4. Real Estate ───────────────────────────────────────────────────────────

class Property(models.Model):
    """
    Real-estate holdings.

    Projection: FV_property = current_value × (1 + appreciation_rate)^n
    Equity = FV_property - remaining_mortgage_balance(n)
    """
    PROPERTY_TYPES = [
        ('primary_home',  'Primary Residence'),
        ('vacation',      'Vacation Home'),
        ('rental',        'Rental Property'),
        ('commercial',    'Commercial Property'),
        ('land',          'Land'),
        ('other',         'Other'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='properties')
    name = models.CharField(max_length=128, help_text="e.g. 'Main Street Home'")
    property_type = models.CharField(max_length=16, choices=PROPERTY_TYPES)

    purchase_price = models.DecimalField(max_digits=14, decimal_places=2)
    purchase_year = models.PositiveIntegerField()
    current_value = models.DecimalField(max_digits=14, decimal_places=2)

    # Override global appreciation rate
    custom_appreciation_rate = models.DecimalField(max_digits=5, decimal_places=2, null=True, blank=True)

    # Rental income
    monthly_rental_income = models.DecimalField(max_digits=10, decimal_places=2, default=0)
    monthly_rental_expenses = models.DecimalField(max_digits=10, decimal_places=2, default=0)

    # Planned events
    planned_sale_year = models.PositiveIntegerField(null=True, blank=True)
    planned_sale_price = models.DecimalField(max_digits=14, decimal_places=2, null=True, blank=True)

    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name_plural = 'Properties'

    def __str__(self):
        return f"{self.user.email} – {self.name}"


# ─── 5. Income Streams ────────────────────────────────────────────────────────

class IncomeStream(models.Model):
    """
    All income sources.  Each has start/end ages for projection windowing.

    Annual income projected: amount × (1 + growth_rate)^(year - start_year)
    """
    INCOME_TYPES = [
        ('salary',          'Salary / Wages'),
        ('self_employment', 'Self-Employment'),
        ('rental',          'Rental Income'),
        ('social_security', 'Social Security'),
        ('pension',         'Pension'),
        ('annuity',         'Annuity'),
        ('dividend',        'Dividends'),
        ('business',        'Business Income'),
        ('other',           'Other'),
    ]
    FREQUENCY = [
        ('monthly',  'Monthly'),
        ('annual',   'Annual'),
        ('one_time', 'One-Time'),
    ]
    OWNER_CHOICES = [('self', 'Me'), ('partner', 'Partner')]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='income_streams')
    name = models.CharField(max_length=128)
    income_type = models.CharField(max_length=20, choices=INCOME_TYPES)
    owner = models.CharField(max_length=8, choices=OWNER_CHOICES, default='self')

    amount = models.DecimalField(max_digits=12, decimal_places=2,
        help_text="Amount per frequency period (gross, pre-tax)")
    frequency = models.CharField(max_length=10, choices=FREQUENCY, default='monthly')

    # Projection window
    start_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True,
        help_text="Age at which this income starts (null = now)")
    end_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True,
        help_text="Age at which this income ends (null = longevity age)")

    # Growth
    custom_growth_rate = models.DecimalField(max_digits=5, decimal_places=2, null=True, blank=True,
        help_text="Override global salary_growth_rate for this stream")

    # Social Security specifics
    ss_benefit_age_62 = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    ss_benefit_age_67 = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    ss_benefit_age_70 = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    ss_claim_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)

    is_taxable = models.BooleanField(default=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user.email} – {self.name}"


# ─── 6. Expenses ─────────────────────────────────────────────────────────────

class ExpenseItem(models.Model):
    """
    Recurring and one-off expenses.

    Real expense projection: amount × (1 + inflation)^n  (inflation-adjusted)
    Healthcare costs modelled separately with higher growth (medical CPI ~5%/yr).
    """
    EXPENSE_TYPES = [
        ('housing',       'Housing'),
        ('food',          'Food & Dining'),
        ('transport',     'Transportation'),
        ('healthcare',    'Healthcare & Insurance'),
        ('education',     'Education'),
        ('entertainment', 'Entertainment'),
        ('travel',        'Travel'),
        ('clothing',      'Clothing'),
        ('personal_care', 'Personal Care'),
        ('subscriptions', 'Subscriptions'),
        ('charity',       'Charitable Giving'),
        ('taxes',         'Taxes'),
        ('other',         'Other'),
    ]
    FREQUENCY = [
        ('monthly',  'Monthly'),
        ('annual',   'Annual'),
        ('one_time', 'One-Time'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='expenses')
    name = models.CharField(max_length=128)
    expense_type = models.CharField(max_length=20, choices=EXPENSE_TYPES)

    amount = models.DecimalField(max_digits=12, decimal_places=2)
    frequency = models.CharField(max_length=10, choices=FREQUENCY, default='monthly')

    # Projection window
    start_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    end_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)

    # Healthcare-specific inflation override
    custom_inflation_rate = models.DecimalField(max_digits=5, decimal_places=2, null=True, blank=True)

    is_retirement_expense = models.BooleanField(default=False,
        help_text="If True, this expense only applies post-retirement")
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user.email} – {self.name}"


# ─── 7. Money Flows (Transfers / Contributions / Withdrawals) ────────────────

class MoneyFlow(models.Model):
    """
    Planned future cash movements — contributions, withdrawals, transfers.

    Examples: "Start withdrawing $3k/mo from IRA at 70",
              "Contribute max to 401k until retirement"
    """
    FLOW_TYPES = [
        ('contribution',   'Contribution'),
        ('withdrawal',     'Withdrawal'),
        ('transfer',       'Transfer Between Accounts'),
        ('rmd',            'Required Minimum Distribution'),
        ('rebalance',      'Portfolio Rebalance'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='money_flows')
    name = models.CharField(max_length=128)
    flow_type = models.CharField(max_length=14, choices=FLOW_TYPES)

    from_account = models.ForeignKey(AssetAccount, null=True, blank=True,
        on_delete=models.SET_NULL, related_name='outflows')
    to_account = models.ForeignKey(AssetAccount, null=True, blank=True,
        on_delete=models.SET_NULL, related_name='inflows')

    amount = models.DecimalField(max_digits=12, decimal_places=2)
    frequency = models.CharField(max_length=10,
        choices=[('monthly','Monthly'),('annual','Annual'),('one_time','One-Time')],
        default='monthly')

    start_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    end_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)

    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.email} – {self.name}"


# ─── 8. Estate Planning ───────────────────────────────────────────────────────

class EstatePlan(models.Model):
    """
    High-level estate planning data.
    Net estate = net_worth(longevity_age) - estate_taxes - bequests
    """
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='estate_plan')

    has_will = models.BooleanField(default=False)
    has_trust = models.BooleanField(default=False)
    has_power_of_attorney = models.BooleanField(default=False)
    has_healthcare_directive = models.BooleanField(default=False)

    # Legacy targets
    target_bequest_amount = models.DecimalField(max_digits=14, decimal_places=2, null=True, blank=True,
        help_text="Total amount the user wishes to leave to heirs")
    charitable_giving_pct = models.DecimalField(max_digits=5, decimal_places=2, default=0,
        help_text="% of estate to donate")

    notes = models.TextField(blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user.email} – Estate Plan"


# ─── 9. Net Worth Projection Snapshot ────────────────────────────────────────

class NetWorthProjection(models.Model):
    """
    Pre-computed year-by-year net worth projection stored as JSON.
    Recomputed whenever any input model changes (via signals or API call).

    Each data point:
    {
      "year": 2026,
      "age": 30.5,
      "total_assets": 285000,
      "total_liabilities": 187000,
      "net_worth": 98000,
      "investment_assets": 85000,
      "real_estate_equity": 63000,
      "liquid_assets": 14000,
      "total_income": 74400,
      "total_expenses": 58200,
      "annual_surplus": 16200,
      "is_retirement_year": false
    }

    Algorithm (per year n, starting from current year):
    1. Grow each AssetAccount: bal_n = bal_{n-1}*(1+r) + contributions
    2. Amortise each Debt: bal_n = amortise(bal_{n-1}, rate, payment)
    3. Apply MoneyFlows (withdrawals reduce asset, contributions add)
    4. Apply RMDs from age 73 (SECURE Act 2.0)
    5. Grow each Property: val_n = val_{n-1}*(1+appreciation)
    6. Net worth = sum(assets) - sum(debts)
    """
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='nw_projection')
    projection_data = models.JSONField(default=list,
        help_text="List of annual net-worth data-points from today to longevity_age")

    # Summary statistics derived from projection
    projected_retirement_net_worth = models.DecimalField(max_digits=14, decimal_places=2, null=True, blank=True)
    projected_peak_net_worth = models.DecimalField(max_digits=14, decimal_places=2, null=True, blank=True)
    projected_peak_year = models.PositiveIntegerField(null=True, blank=True)
    retirement_success_probability = models.DecimalField(max_digits=5, decimal_places=2, null=True, blank=True,
        help_text="Monte Carlo success rate (%) — portfolio survives to longevity_age")

    # Flags
    portfolio_depleted = models.BooleanField(default=False,
        help_text="True if projection shows portfolio going to zero before longevity_age")
    depletion_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)

    computed_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user.email} – NW Projection (computed {self.computed_at:%Y-%m-%d})"


# ─── 10. Plan Section Completion Tracker ─────────────────────────────────────

class PlanSectionCompletion(models.Model):
    """
    Tracks how complete each section of the user's financial plan is.
    Mirrors the Boldin completion-card UI.

    completed_items / total_items → progress ring percentage.
    """
    SECTIONS = [
        ('linked_accounts',    'Linked Accounts'),
        ('assets_liabilities', 'Assets & Liabilities'),
        ('property',           'Property & Real Estate'),
        ('income',             'Income Streams'),
        ('spending',           'Spending & Insurance'),
        ('cash_flows',         'Cash Flow Projections'),
        ('wealth_transfer',    'Wealth Transfer'),
        ('return_assumptions', 'Return Assumptions'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='plan_sections')
    section_id = models.CharField(max_length=32, choices=SECTIONS)

    total_items = models.PositiveIntegerField(default=0)
    completed_items = models.PositiveIntegerField(default=0)
    is_complete = models.BooleanField(default=False)

    last_updated = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('user', 'section_id')

    def completion_pct(self):
        if self.total_items == 0:
            return 0
        return round((self.completed_items / self.total_items) * 100)

    def __str__(self):
        return f"{self.user.email} – {self.section_id} ({self.completed_items}/{self.total_items})"


# ─── 11. Life Events ──────────────────────────────────────────────────────────

class LifeEvent(models.Model):
    """
    Significant future events that affect the projection.
    Examples: marriage, child, home purchase, job change, inheritance.
    """
    EVENT_TYPES = [
        ('retirement',   'Retirement'),
        ('marriage',     'Marriage'),
        ('divorce',      'Divorce'),
        ('child',        'Child / Dependent'),
        ('home_buy',     'Home Purchase'),
        ('home_sell',    'Home Sale'),
        ('inheritance',  'Inheritance'),
        ('job_change',   'Job Change'),
        ('education',    'Education Expense'),
        ('medical',      'Major Medical Event'),
        ('business',     'Business Start / Sale'),
        ('custom',       'Custom Event'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='life_events')
    event_type = models.CharField(max_length=16, choices=EVENT_TYPES)
    label = models.CharField(max_length=128)
    event_year = models.PositiveIntegerField()
    event_age = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)

    # Financial impact
    one_time_amount = models.DecimalField(max_digits=14, decimal_places=2, default=0,
        help_text="Positive = inflow (inheritance), Negative = outflow (tuition)")
    monthly_impact = models.DecimalField(max_digits=10, decimal_places=2, default=0,
        help_text="Recurring monthly cash-flow change starting from event year")
    impact_duration_years = models.PositiveIntegerField(null=True, blank=True)

    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['event_year']

    def __str__(self):
        return f"{self.user.email} – {self.label} ({self.event_year})"