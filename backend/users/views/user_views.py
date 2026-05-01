## File: `fynnances/users/views/user_views.py`

from rest_framework import viewsets, filters, status
from rest_framework.response import Response
from rest_framework.permissions import IsAuthenticated, IsAdminUser
from rest_framework.decorators import action

from users.models import FynnancesUser
from users.serializer import UserSerializer
from users.permissions import IsOwnerOrAdmin


class UserViewSet(viewsets.ModelViewSet):
    """
    Complete user management ViewSet.

    GET    /api/users/                    → List users (admin)
    GET    /api/users/me/                 → Get current user
    GET    /api/users/{id}/              → Get user by ID
    PATCH  /api/users/{id}/              → Partial update
    DELETE /api/users/{id}/              → Delete user (admin)
    POST   /api/users/{id}/change-password/  → Change password
    """

    queryset = FynnancesUser.objects.all()
    serializer_class = UserSerializer
    filter_backends = [filters.SearchFilter, filters.OrderingFilter]
    search_fields = ["first_name", "last_name", "username", "email"]
    ordering_fields = ["created_at", "updated_at"]
    ordering = ["-created_at"]

    def get_permissions(self):
        if self.action == "create":
            permission_classes = [IsAdminUser]
        elif self.action == "list":
            permission_classes = [IsAdminUser]
        elif self.action in ["retrieve", "me"]:
            permission_classes = [IsAuthenticated]
        elif self.action in ["update", "partial_update", "destroy", "change_password"]:
            permission_classes = [IsAuthenticated, IsOwnerOrAdmin]
        else:
            permission_classes = [IsAuthenticated]
        return [permission() for permission in permission_classes]

    # ── Custom Actions ─────────────────────────────────────────────────────────

    @action(detail=False, methods=["get"])
    def me(self, request):
        """GET /api/users/me/ — current user profile."""
        serializer = self.get_serializer(request.user)
        return Response(serializer.data)

    @action(detail=True, methods=["post"], url_path="change-password")
    def change_password(self, request, pk=None):
        """POST /api/users/{id}/change-password/"""
        user = self.get_object()

        if request.user != user and not request.user.is_staff:
            return Response(
                {"detail": "You can only change your own password."},
                status=status.HTTP_403_FORBIDDEN,
            )

        old_password = request.data.get("old_password", "").strip()
        new_password = request.data.get("new_password", "").strip()

        if not old_password or not new_password:
            return Response(
                {"error": "Both old_password and new_password are required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if not user.check_password(old_password):
            return Response(
                {"error": "Current password is incorrect."},
                status=status.HTTP_401_UNAUTHORIZED,
            )

        user.set_password(new_password)
        user.save(update_fields=["password", "updated_at"])

        return Response({"message": "Password changed successfully."}, status=status.HTTP_200_OK)