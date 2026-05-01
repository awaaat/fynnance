## File: fynnances/users/serializer/user_serializer.py
##
## Fix: migration 0002 renamed the PK field from `user_id` → `id`.
## The serializer fields list still referenced "user_id" which caused
## AttributeError on /api/users/me/ after login.

from django.contrib.auth.password_validation import validate_password
from rest_framework import serializers

from users.models import FynnancesUser
from users.services import UserRegistrationService


class UserRegistrationSerializer(serializers.Serializer):
    """
    Registration serializer.

    username is optional — the service auto-generates one from the email
    prefix and deduplicates it if needed.
    """
    email            = serializers.EmailField()
    first_name       = serializers.CharField(max_length=100)
    last_name        = serializers.CharField(max_length=100)
    password         = serializers.CharField(write_only=True, validators=[validate_password])
    confirm_password = serializers.CharField(write_only=True)
    country          = serializers.ChoiceField(
        choices=FynnancesUser.Country.choices,
        default="US",
        required=False,
    )
    username         = serializers.CharField(max_length=50, required=False, allow_blank=True)

    def validate_email(self, value: str) -> str:
        value = value.strip().lower()
        if UserRegistrationService.email_exists(value):
            raise serializers.ValidationError(
                "An account with this email address already exists."
            )
        return value

    def validate_first_name(self, value: str) -> str:
        value = value.strip()
        if not value.replace("-", "").replace("'", "").isalpha():
            raise serializers.ValidationError(
                "First name may only contain letters, hyphens, and apostrophes."
            )
        return value

    def validate_last_name(self, value: str) -> str:
        value = value.strip()
        if not value.replace("-", "").replace("'", "").isalpha():
            raise serializers.ValidationError(
                "Last name may only contain letters, hyphens, and apostrophes."
            )
        return value

    def validate(self, attrs: dict) -> dict:
        if attrs["password"] != attrs.pop("confirm_password"):
            raise serializers.ValidationError({"confirm_password": "Passwords do not match."})
        return attrs


class UserSerializer(serializers.ModelSerializer):
    """Read/update serializer for the authenticated user's own profile."""

    full_name            = serializers.SerializerMethodField()
    is_trial_active      = serializers.SerializerMethodField()
    trial_days_remaining = serializers.SerializerMethodField()
    # Expose the UUID PK as user_id for frontend compatibility
    user_id              = serializers.UUIDField(source='id', read_only=True)

    class Meta:
        model = FynnancesUser
        fields = [
            "user_id",        # serialized from `id` via source= above
            "email",
            "username",
            "first_name",
            "last_name",
            "full_name",
            "country",
            "currency",
            "profile_picture",
            "auth_provider",
            "is_email_verified",
            "subscription_plan",
            "is_trial_active",
            "trial_days_remaining",
            "trial_start",
            "trial_end",
            "stripe_customer_id",
            "created_at",
            "updated_at",
        ]
        read_only_fields = [
            "user_id",
            "email",
            "auth_provider",
            "is_email_verified",
            "subscription_plan",
            "trial_start",
            "trial_end",
            "stripe_customer_id",
            "created_at",
            "updated_at",
        ]

    def get_full_name(self, obj):            return obj.full_name
    def get_is_trial_active(self, obj):      return obj.is_trial_active
    def get_trial_days_remaining(self, obj): return obj.trial_days_remaining