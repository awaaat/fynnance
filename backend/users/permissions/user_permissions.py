## File: `fynnances/users/permissions/user_permissions.py`

from rest_framework.permissions import BasePermission


class IsOwnerOrAdmin(BasePermission):
    """Allow access only to the resource owner or an admin."""

    def has_object_permission(self, request, view, obj):
        if request.user and request.user.is_staff:
            return True
        return obj == request.user