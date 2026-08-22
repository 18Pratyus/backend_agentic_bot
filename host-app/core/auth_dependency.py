"""FastAPI dependency that turns `Authorization: Bearer <token>` into a user_id.

Every route that needs the caller's identity depends on get_current_user,
never decodes a token itself.
"""

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from core.jwt_verify import AccessTokenClaims, TokenInvalidError, decode_access_token

_bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AccessTokenClaims:
    if credentials is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing Authorization header")

    try:
        return decode_access_token(credentials.credentials)
    except TokenInvalidError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"Invalid access token: {exc}") from exc
