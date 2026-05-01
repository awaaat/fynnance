## File: fynnances/users/urls.py

from django.urls import path, include
from rest_framework import routers
from rest_framework_simplejwt.views import TokenRefreshView

from users.views import (
    UserViewSet,
    RegisterView,
    VerifyEmailView,
    RequestEmailVerificationView,
    PasswordResetRequestView,
    PasswordResetConfirmView,
    GoogleLoginView,
    LinkedInLoginView,
)
from users.auth import CustomTokenObtainPairView

router = routers.DefaultRouter()
router.register(r"users", UserViewSet, basename="user")

urlpatterns = [
    path("", include(router.urls)),

    # ── Registration ──────────────────────────────────────────────────────────
    path("users/auth/register/",          RegisterView.as_view(),         name="register"),

    # ── Login / token ─────────────────────────────────────────────────────────
    path("users/auth/login/",             CustomTokenObtainPairView.as_view(), name="login"),
    path("users/auth/token/refresh/",     TokenRefreshView.as_view(),     name="token-refresh"),

    # ── Optional email verification (initiated from dashboard) ────────────────
    path("users/auth/send-verification/", RequestEmailVerificationView.as_view(), name="send-verification"),
    path("users/auth/verify/<str:uidb64>/<str:token>/", VerifyEmailView.as_view(), name="verify-email"),

    # ── Password reset ────────────────────────────────────────────────────────
    path("users/auth/password-reset/",         PasswordResetRequestView.as_view(),  name="password-reset"),
    path("users/auth/password-reset-confirm/", PasswordResetConfirmView.as_view(), name="password-reset-confirm"),

    # ── Social OAuth ──────────────────────────────────────────────────────────
    path("users/social/google/",   GoogleLoginView.as_view(),   name="google-login"),
    path("users/social/linkedin/", LinkedInLoginView.as_view(), name="linkedin-login"),
]

# ════════════════════════════════════════════════════════════════════════════
# ENDPOINT REFERENCE
# ════════════════════════════════════════════════════════════════════════════
#
# POST  /api/users/auth/register/                → Register (active immediately)
# POST  /api/users/auth/login/                   → Login → {access, refresh, user}
# POST  /api/users/auth/token/refresh/           → Refresh access token
#
# POST  /api/users/auth/send-verification/       → [Auth] Request verification email
# GET   /api/users/auth/verify/<uid>/<token>/    → Confirm email via link
#
# POST  /api/users/auth/password-reset/          → Request reset link
# POST  /api/users/auth/password-reset-confirm/  → Confirm reset
#
# POST  /api/users/social/google/                → Google OAuth login
# POST  /api/users/social/linkedin/              → LinkedIn OAuth login
#
# GET   /api/users/                              → List users (admin only)
# GET   /api/users/me/                           → Current user profile
# GET   /api/users/{id}/                         → Get user (owner/admin)
# PATCH /api/users/{id}/                         → Update profile
# POST  /api/users/{id}/change-password/         → Change password