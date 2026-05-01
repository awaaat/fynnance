import uuid
from django.db import models
from django.contrib.auth.models import AbstractUser, Permission, Group
from django.utils import timezone
from django.core.exceptions import ValidationError


class FynnancesUser(AbstractUser):

    class SubscriptionPlan(models.TextChoices):
        FREE_TRIAL = "free_trial", "Free Trial"
        ESSENTIAL = "essential", "Essential ($19/mo)"
        PRO = "pro", "Pro ($49/mo)"
        ADVISOR = "advisor", "Advisor ($199/mo)"

    class AuthProvider(models.TextChoices):
        EMAIL = "email", "Email"
        GOOGLE = "google", "Google"
        LINKEDIN = "linkedin", "LinkedIn"

    class Country(models.TextChoices):
        US = "US", "United States"
        UK = "GB", "United Kingdom"
        CA = "CA", "Canada"
        AU = "AU", "Australia"

    # ── Core Identity ──────────────────────────────────────────
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    email = models.EmailField(unique=True, null=False, blank=False)
    username = models.CharField(max_length=50, unique=True, blank=False, null=False)
    first_name = models.CharField(max_length=100, blank=False, null=False)
    last_name = models.CharField(max_length=100, blank=False, null=False)

    # ── Auth ───────────────────────────────────────────────────
    auth_provider = models.CharField(
        max_length=20,
        choices=AuthProvider.choices,
        default=AuthProvider.EMAIL,
    )
    is_email_verified = models.BooleanField(default=False)
    is_active = models.BooleanField(default=True)

    # Verification
    verification_token = models.CharField(max_length=255, blank=True, null=True)
    verification_expiry = models.DateTimeField(blank=True, null=True)

    # ── Subscription ───────────────────────────────────────────
    subscription_plan = models.CharField(
        max_length=20,
        choices=SubscriptionPlan.choices,
        default=SubscriptionPlan.FREE_TRIAL,
    )
    trial_start = models.DateTimeField(null=True, blank=True)
    trial_end = models.DateTimeField(null=True, blank=True)
    stripe_customer_id = models.CharField(max_length=255, blank=True, null=True)

    # ── Region ─────────────────────────────────────────────────
    country = models.CharField(
        max_length=2,
        choices=Country.choices,
        blank=False,
        null=False,
    )
    currency = models.CharField(max_length=3, blank=True, null=True)

    # ── Profile ────────────────────────────────────────────────
    profile_picture = models.URLField(max_length=500, blank=True, null=True)

    # ── Timestamps ─────────────────────────────────────────────
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    # ── Resolve clashes with AbstractUser ─────────────────────
    groups = models.ManyToManyField(
        Group,
        related_name="fynnances_user_groups",
        blank=True,
    )
    user_permissions = models.ManyToManyField(
        Permission,
        related_name="fynnances_user_permissions",
        blank=True,
    )

    USERNAME_FIELD = "email"
    REQUIRED_FIELDS = ["username"]

    class Meta:
        db_table = "users"
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.first_name} {self.last_name} ({self.email})"

    def get_username(self):
        return self.email

    @property
    def full_name(self):
        return f"{self.first_name} {self.last_name}".strip()

    @property
    def is_trial_active(self):
        if not self.trial_end:
            return False
        return timezone.now() <= self.trial_end

    @property
    def trial_days_remaining(self):
        if not self.trial_end:
            return 0
        delta = self.trial_end - timezone.now()
        return max(0, delta.days)

    def clean(self):
        if not self.first_name.isalpha() or not self.last_name.isalpha():
            raise ValidationError("First name and last name must only contain letters.")

    def set_currency_from_country(self):
        currency_map = {"US": "USD", "GB": "GBP", "CA": "CAD", "AU": "AUD"}
        self.currency = currency_map.get(self.country, "USD")