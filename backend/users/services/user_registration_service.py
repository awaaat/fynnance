## File: fynnances/users/services/user_registration_service.py

import logging
import os
import re
import socket
import dns.resolver
from datetime import timedelta

from django.conf import settings
from django.contrib.auth.tokens import PasswordResetTokenGenerator
from django.core.mail import EmailMessage
from django.utils import timezone
from django.utils.encoding import force_bytes, force_str
from django.utils.http import urlsafe_base64_decode, urlsafe_base64_encode

from users.models import FynnancesUser

# ── Logging ───────────────────────────────────────────────────────────────────

LOG_DIR = os.path.join(settings.BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger("users.registration")
if not logger.handlers:
    handler = logging.FileHandler(os.path.join(LOG_DIR, "registration.log"))
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

CURRENCY_MAP = {"US": "USD", "GB": "GBP", "CA": "CAD", "AU": "AUD"}

# Basic regex — not exhaustive, but catches obvious garbage before the MX check
_EMAIL_RE = re.compile(
    r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
)


# ── Email validation ──────────────────────────────────────────────────────────

def _validate_email_format(email: str) -> None:
    """Raise ValueError if the email fails basic format validation."""
    if not _EMAIL_RE.match(email):
        raise ValueError("Please enter a valid email address.")


def _validate_email_domain(email: str) -> None:
    """
    Raise ValueError if the email's domain has no MX records.
    This rules out made-up domains (e.g. user@notreal.xyz) without
    sending any email or requiring a third-party service.

    Falls back silently if DNS is unavailable (e.g. CI / offline dev),
    so it never blocks registration due to network conditions.
    """
    domain = email.split("@", 1)[1].lower()
    try:
        answers = dns.resolver.resolve(domain, "MX", lifetime=5)
        if not answers:
            raise ValueError(
                f"The email domain '{domain}' does not appear to accept email. "
                "Please use a real email address."
            )
    except dns.resolver.NXDOMAIN:
        raise ValueError(
            f"The email domain '{domain}' does not exist. "
            "Please use a real email address."
        )
    except dns.resolver.NoAnswer:
        # Domain exists but has no MX — also invalid for email
        raise ValueError(
            f"The email domain '{domain}' cannot receive email. "
            "Please use a real email address."
        )
    except (dns.resolver.Timeout, dns.exception.DNSException, OSError):
        # Network unavailable or DNS misconfigured — fail open so we never
        # accidentally block legitimate users due to infra issues.
        logger.warning(f"DNS MX lookup failed for domain '{domain}' — skipping domain check.")


def validate_email_address(email: str) -> None:
    """Public entry point: format check then domain MX check."""
    email = email.strip().lower()
    _validate_email_format(email)
    _validate_email_domain(email)


# ── Registration service ──────────────────────────────────────────────────────

class UserRegistrationService:

    # ── Uniqueness guards ─────────────────────────────────────────────────────

    @staticmethod
    def email_exists(email: str) -> bool:
        return FynnancesUser.objects.filter(email__iexact=email.strip()).exists()

    @staticmethod
    def username_exists(username: str) -> bool:
        return FynnancesUser.objects.filter(username__iexact=username.strip()).exists()

    # ── Core registration ─────────────────────────────────────────────────────

    @staticmethod
    def create_user(data: dict) -> FynnancesUser:
        """
        Create and immediately activate a new user account.

        No email verification is required to log in. The account is active
        from the moment of registration. Email verification is an optional
        post-login action surfaced in the dashboard.
        """
        email = data["email"].strip().lower()
        password = data.get("password")
        country = data.get("country", "US")

        # Validate the email address (format + MX record)
        validate_email_address(email)

        if UserRegistrationService.email_exists(email):
            raise ValueError("An account with this email address already exists.")

        username = data.get("username") or email.split("@")[0]

        # Make username unique if it clashes
        if UserRegistrationService.username_exists(username):
            base = username
            suffix = 1
            while UserRegistrationService.username_exists(f"{base}{suffix}"):
                suffix += 1
            username = f"{base}{suffix}"

        try:
            user = FynnancesUser.objects.create_user(
                email=email,
                username=username,
                first_name=data["first_name"].strip(),
                last_name=data["last_name"].strip(),
                country=country,
                currency=CURRENCY_MAP.get(country, "USD"),
                auth_provider=FynnancesUser.AuthProvider.EMAIL,
                subscription_plan=FynnancesUser.SubscriptionPlan.FREE_TRIAL,
                trial_start=timezone.now(),
                trial_end=timezone.now() + timedelta(days=7),
                password=password,
                # Account is ACTIVE immediately — no email gate
                is_active=True,
                is_email_verified=False,
            )
            logger.info(f"User registered: {user.email} (id={user.user_id})")
            return user

        except Exception as exc:
            logger.error(f"Registration failed for {email}: {exc}")
            raise

    # ── Optional email verification ───────────────────────────────────────────

    @staticmethod
    def send_verification_email(user: FynnancesUser) -> None:
        """
        Send a verification email. Called optionally from the dashboard,
        not during registration. Generates a fresh token each time so
        the user can re-request verification.
        """
        if user.is_email_verified:
            # Nothing to do — idempotent
            return

        try:
            token = PasswordResetTokenGenerator().make_token(user)
            uid = urlsafe_base64_encode(force_bytes(user.user_id))

            user.verification_token = token
            user.verification_expiry = timezone.now() + timedelta(hours=24)
            user.save(update_fields=["verification_token", "verification_expiry"])

            verify_url = (
                f"{settings.SITE_URL}/api/users/auth/verify/{uid}/{token}/"
            )

            EmailMessage(
                subject="Verify your Fynnances email address",
                body=(
                    f"Hi {user.first_name},\n\n"
                    f"Click the link below to verify your email address:\n\n"
                    f"{verify_url}\n\n"
                    "This link expires in 24 hours.\n\n"
                    "If you didn't request this, you can safely ignore it.\n\n"
                    "— The Fynnances Team"
                ),
                from_email=settings.DEFAULT_FROM_EMAIL,
                to=[user.email],
            ).send(fail_silently=False)

            logger.info(f"Verification email sent to {user.email}")

        except Exception as exc:
            logger.error(f"Failed to send verification email to {user.email}: {exc}")
            raise

    @staticmethod
    def activate_user_account(uidb64: str, token: str) -> FynnancesUser:
        """Verify the email via the link sent from the dashboard."""
        try:
            uid = force_str(urlsafe_base64_decode(uidb64))
            user = FynnancesUser.objects.get(user_id=uid)
        except (TypeError, ValueError, FynnancesUser.DoesNotExist):
            raise ValueError("Invalid verification link.")

        if user.is_email_verified:
            # Already verified — treat as success, not an error
            return user

        if user.verification_expiry and user.verification_expiry < timezone.now():
            raise ValueError("This verification link has expired. Please request a new one.")

        if not PasswordResetTokenGenerator().check_token(user, token):
            raise ValueError("Invalid or already-used verification token.")

        user.is_email_verified = True
        user.verification_token = ""
        user.verification_expiry = None
        user.save(update_fields=["is_email_verified", "verification_token", "verification_expiry"])

        logger.info(f"Email verified: {user.email}")
        return user

    # ── Password reset ────────────────────────────────────────────────────────

    @staticmethod
    def send_password_reset_link(user: FynnancesUser) -> None:
        try:
            token = PasswordResetTokenGenerator().make_token(user)
            uid = urlsafe_base64_encode(force_bytes(user.user_id))
            reset_url = f"{settings.SITE_URL}/reset-password/{uid}/{token}/"

            EmailMessage(
                subject="Reset your Fynnances password",
                body=(
                    f"Hi {user.first_name},\n\n"
                    f"Reset your password here:\n\n{reset_url}\n\n"
                    "This link expires in 1 hour.\n\n"
                    "If you didn't request a password reset, you can safely ignore this.\n\n"
                    "— The Fynnances Team"
                ),
                from_email=settings.DEFAULT_FROM_EMAIL,
                to=[user.email],
            ).send(fail_silently=False)

            logger.info(f"Password reset email sent to {user.email}")

        except Exception as exc:
            logger.error(f"Failed to send password reset to {user.email}: {exc}")
            raise

    @staticmethod
    def confirm_password_reset(uidb64: str, token: str, new_password: str) -> FynnancesUser:
        try:
            uid = force_str(urlsafe_base64_decode(uidb64))
            user = FynnancesUser.objects.get(user_id=uid)
        except (TypeError, ValueError, FynnancesUser.DoesNotExist):
            raise ValueError("Invalid reset link.")

        if not PasswordResetTokenGenerator().check_token(user, token):
            raise ValueError("This reset link is invalid or has already been used.")

        user.set_password(new_password)
        user.save(update_fields=["password", "updated_at"])
        logger.info(f"Password reset completed: {user.email}")
        return user