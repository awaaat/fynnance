## File: fynnances/users/views/registration_views.py

from rest_framework import generics, status
from rest_framework.response import Response
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.views import APIView

from users.models import FynnancesUser
from users.serializer import UserRegistrationSerializer
from users.services import UserRegistrationService


class RegisterView(generics.GenericAPIView):
    """
    POST /api/users/auth/register/

    Register a new user. The account is immediately active — no email
    verification is required to log in. Email verification is an optional
    action available from the dashboard.
    """
    serializer_class = UserRegistrationSerializer
    permission_classes = [AllowAny]

    def post(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        try:
            user = UserRegistrationService.create_user(serializer.validated_data)
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as exc:
            return Response(
                {"detail": "Registration failed. Please try again."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        return Response(
            {
                "user_id": str(user.user_id),
                "message": "Account created successfully. You can now log in.",
            },
            status=status.HTTP_201_CREATED,
        )


class RequestEmailVerificationView(APIView):
    """
    POST /api/users/auth/send-verification/

    Authenticated endpoint — lets a logged-in user request a verification
    email from the dashboard. Rate-limited by the service layer.
    """
    permission_classes = [IsAuthenticated]

    def post(self, request):
        user = request.user
        if user.is_email_verified:
            return Response(
                {"detail": "Your email is already verified."},
                status=status.HTTP_200_OK,
            )
        try:
            UserRegistrationService.send_verification_email(user)
            return Response(
                {"detail": "Verification email sent. Please check your inbox."},
                status=status.HTTP_200_OK,
            )
        except Exception as exc:
            return Response(
                {"detail": "Failed to send verification email. Please try again later."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


class VerifyEmailView(generics.GenericAPIView):
    """
    GET /api/users/auth/verify/<uidb64>/<token>/

    Activates email verification via the link sent from the dashboard.
    """
    permission_classes = [AllowAny]

    def get(self, request, uidb64, token):
        try:
            UserRegistrationService.activate_user_account(uidb64, token)
            return Response(
                {"detail": "Email verified successfully."},
                status=status.HTTP_200_OK,
            )
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception:
            return Response(
                {"detail": "Verification failed. Please request a new link."},
                status=status.HTTP_400_BAD_REQUEST,
            )


class PasswordResetRequestView(generics.GenericAPIView):
    """
    POST /api/users/auth/password-reset/

    Sends a password reset link. Always returns 200 to avoid
    leaking which emails are registered.
    """
    permission_classes = [AllowAny]

    def post(self, request, *args, **kwargs):
        email = request.data.get("email", "").strip().lower()
        if not email:
            return Response(
                {"detail": "Email is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        _SAFE_RESPONSE = Response(
            {"detail": "If an account exists with that email, a reset link has been sent."},
            status=status.HTTP_200_OK,
        )

        try:
            user = FynnancesUser.objects.get(email__iexact=email)
        except FynnancesUser.DoesNotExist:
            return _SAFE_RESPONSE

        try:
            UserRegistrationService.send_password_reset_link(user)
        except Exception:
            # Log internally but don't reveal failure to the client
            pass

        return _SAFE_RESPONSE


class PasswordResetConfirmView(generics.GenericAPIView):
    """
    POST /api/users/auth/password-reset-confirm/
    """
    permission_classes = [AllowAny]

    def post(self, request, *args, **kwargs):
        uid          = request.data.get("uid", "").strip()
        token        = request.data.get("token", "").strip()
        new_password = request.data.get("new_password", "").strip()

        if not all([uid, token, new_password]):
            return Response(
                {"detail": "uid, token, and new_password are all required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            UserRegistrationService.confirm_password_reset(uid, token, new_password)
            return Response(
                {"detail": "Password reset successful. You can now log in."},
                status=status.HTTP_200_OK,
            )
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception:
            return Response(
                {"detail": "Password reset failed. Please try again."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )