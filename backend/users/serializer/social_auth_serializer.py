## File: `fynnances/users/serializer/social_auth_serializer.py`

from rest_framework import serializers


class SocialAuthSerializer(serializers.Serializer):
    """Accepts the OAuth access token from the frontend."""
    access_token = serializers.CharField(required=True)