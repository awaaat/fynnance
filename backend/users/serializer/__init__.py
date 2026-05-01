from .user_serializer import UserRegistrationSerializer, UserSerializer
from .social_auth_serializer import SocialAuthSerializer

# Aliases used elsewhere in the codebase
UserProfileSerializer = UserSerializer
GoogleAuthSerializer = SocialAuthSerializer
LinkedInAuthSerializer = SocialAuthSerializer

__all__ = [
    'UserRegistrationSerializer',
    'UserSerializer',
    'UserProfileSerializer',
    'SocialAuthSerializer',
    'GoogleAuthSerializer',
    'LinkedInAuthSerializer',
]