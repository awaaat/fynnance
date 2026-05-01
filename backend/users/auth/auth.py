## File: fynnances/users/auth/auth.py

from rest_framework_simplejwt.serializers import TokenObtainPairSerializer
from rest_framework_simplejwt.views import TokenObtainPairView
from rest_framework import exceptions

from users.models import FynnancesUser


class CustomTokenObtainPairSerializer(TokenObtainPairSerializer):
    """
    Custom login serializer.

    - Accepts email as the identifier (not username)
    - Returns user payload alongside the token pair
    - Does NOT gate login on email verification — users log in immediately
      after registration; verification is optional and done from the dashboard
    """

    def validate(self, attrs: dict) -> dict:
        email    = (attrs.get("email") or attrs.get("username") or "").strip().lower()
        password = attrs.get("password", "")

        if not email or not password:
            raise exceptions.ValidationError("Email and password are required.")

        try:
            user = FynnancesUser.objects.get(email__iexact=email)
        except FynnancesUser.DoesNotExist:
            # Generic message — don't reveal whether the email exists
            raise exceptions.AuthenticationFailed(
                "No account found with those credentials."
            )

        if not user.check_password(password):
            raise exceptions.AuthenticationFailed(
                "No account found with those credentials."
            )

        if not user.is_active:
            # This should only happen if an admin manually deactivated the account
            raise exceptions.AuthenticationFailed(
                "This account has been deactivated. Please contact support."
            )

        # ── Email verification is NOT a login gate ──────────────────────────
        # is_email_verified is surfaced in the token payload so the frontend
        # can decide whether to show the verification nudge in the dashboard.

        refresh = self.get_token(user)

        return {
            "refresh": str(refresh),
            "access":  str(refresh.access_token),
            "user": {
                "user_id":              str(user.id),
                "email":                user.email,
                "full_name":            user.full_name,
                "first_name":           user.first_name,
                "subscription_plan":    user.subscription_plan,
                "is_trial_active":      user.is_trial_active,
                "trial_days_remaining": user.trial_days_remaining,
                "country":              user.country,
                "currency":             user.currency,
                # Front-end uses this to decide whether to show the verify banner
                "is_email_verified":    user.is_email_verified,
            },
        }


class CustomTokenObtainPairView(TokenObtainPairView):
    serializer_class = CustomTokenObtainPairSerializer