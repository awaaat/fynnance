## File: `fynnances/users/auth/social_auth.py`

import requests
from datetime import timedelta

from django.utils import timezone
from rest_framework_simplejwt.tokens import RefreshToken

from users.models import FynnancesUser


class SocialAuthService:

    CURRENCY_MAP = {"US": "USD", "GB": "GBP", "CA": "CAD", "AU": "AUD"}

    @staticmethod
    def _issue_tokens(user: FynnancesUser) -> dict:
        refresh = RefreshToken.for_user(user)
        return {
            "refresh": str(refresh),
            "access": str(refresh.access_token),
            "user": {
                "user_id": str(user.id),   # ← was user.user_id
                "email": user.email,
                "full_name": user.full_name,
                "subscription_plan": user.subscription_plan,
                "is_trial_active": user.is_trial_active,
                "trial_days_remaining": user.trial_days_remaining,
                "country": user.country,
                "currency": user.currency,
            },
        }

    @staticmethod
    def google_login(access_token: str) -> dict:
        """
        Exchange a Google OAuth access token for a Fynnances JWT pair.
        Creates the user on first login.
        """
        response = requests.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=10,
        )
        if response.status_code != 200:
            raise ValueError("Invalid Google access token.")

        payload = response.json()
        email = payload.get("email")

        if not email:
            raise ValueError("Google did not return an email address.")

        user = FynnancesUser.objects.filter(email=email).first()

        if user:
            if user.auth_provider != FynnancesUser.AuthProvider.GOOGLE:
                raise ValueError(
                    "An account with this email already exists. Please log in with email and password."
                )
        else:
            now = timezone.now()
            user = FynnancesUser.objects.create_user(
                email=email,
                username=email.split("@")[0],
                first_name=payload.get("given_name", ""),
                last_name=payload.get("family_name", ""),
                auth_provider=FynnancesUser.AuthProvider.GOOGLE,
                is_email_verified=payload.get("email_verified", False),
                is_active=True,
                subscription_plan=FynnancesUser.SubscriptionPlan.FREE_TRIAL,
                trial_start=now,
                trial_end=now + timedelta(days=7),
                country="US",   # default; user updates in onboarding
                currency="USD",
                password=None,
            )

        return SocialAuthService._issue_tokens(user)

    @staticmethod
    def linkedin_login(access_token: str) -> dict:
        """
        Exchange a LinkedIn OAuth access token for a Fynnances JWT pair.
        Creates the user on first login.
        """
        headers = {"Authorization": f"Bearer {access_token}"}

        profile_resp = requests.get(
            "https://api.linkedin.com/v2/me"
            "?projection=(id,localizedFirstName,localizedLastName)",
            headers=headers,
            timeout=10,
        )
        if profile_resp.status_code != 200:
            raise ValueError("Invalid LinkedIn access token.")

        profile = profile_resp.json()

        email_resp = requests.get(
            "https://api.linkedin.com/v2/emailAddress"
            "?q=members&projection=(elements*(handle~))",
            headers=headers,
            timeout=10,
        )
        elements = email_resp.json().get("elements", [])
        email = elements[0]["handle~"]["emailAddress"] if elements else None

        if not email:
            raise ValueError("LinkedIn did not return an email address.")

        user = FynnancesUser.objects.filter(email=email).first()

        if user:
            if user.auth_provider != FynnancesUser.AuthProvider.LINKEDIN:
                raise ValueError(
                    "An account with this email already exists. Please log in with email and password."
                )
        else:
            now = timezone.now()
            user = FynnancesUser.objects.create_user(
                email=email,
                username=email.split("@")[0],
                first_name=profile.get("localizedFirstName", ""),
                last_name=profile.get("localizedLastName", ""),
                auth_provider=FynnancesUser.AuthProvider.LINKEDIN,
                is_email_verified=True,
                is_active=True,
                subscription_plan=FynnancesUser.SubscriptionPlan.FREE_TRIAL,
                trial_start=now,
                trial_end=now + timedelta(days=7),
                country="US",
                currency="USD",
                password=None,
            )

        return SocialAuthService._issue_tokens(user)