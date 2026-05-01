## File: `fynnances/users/admin.py`

from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin

from users.models import FynnancesUser


@admin.register(FynnancesUser)
class FynnancesUserAdmin(BaseUserAdmin):
    list_display = [
        "email", "full_name", "country",
        "subscription_plan", "is_email_verified",
        "is_active", "created_at",
    ]
    list_filter = ["subscription_plan", "auth_provider", "country", "is_email_verified", "is_staff"]
    search_fields = ["email", "first_name", "last_name", "username"]
    ordering = ["-created_at"]

    fieldsets = (
        (None, {"fields": ("email", "username", "password")}),
        ("Personal", {"fields": ("first_name", "last_name", "profile_picture")}),
        ("Region", {"fields": ("country", "currency")}),
        ("Auth", {"fields": ("auth_provider", "is_email_verified", "verification_token", "verification_expiry")}),
        ("Subscription", {"fields": ("subscription_plan", "trial_start", "trial_end", "stripe_customer_id")}),
        ("Permissions", {"fields": ("is_active", "is_staff", "is_superuser", "groups", "user_permissions")}),
        ("Timestamps", {"fields": ("created_at", "updated_at")}),
    )
    readonly_fields = ["created_at", "updated_at"]

    add_fieldsets = (
        (None, {
            "classes": ("wide",),
            "fields": ("email", "username", "first_name", "last_name", "country", "password1", "password2"),
        }),
    )