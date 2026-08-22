"""Verifies access tokens issued by the Next.js frontend (lib/auth/jwt-sign.ts).

Next.js signs with jose: HS256, raw env-string secret, payload {sub, username}.
PyJWT verifies the same way here — token issuance stays entirely on the
Next.js side, this backend only ever reads/validates.
"""

from dataclasses import dataclass

import jwt
from jwt import InvalidTokenError

from core.config import get_settings


class TokenInvalidError(Exception):
    pass


@dataclass(frozen=True)
class AccessTokenClaims:
    user_id: str
    username: str


def decode_access_token(token: str) -> AccessTokenClaims:
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.jwt_access_secret, algorithms=["HS256"])
    except InvalidTokenError as exc:
        raise TokenInvalidError(str(exc)) from exc

    sub = payload.get("sub")
    username = payload.get("username")
    if not sub or not username:
        raise TokenInvalidError("access token missing sub/username claim")

    return AccessTokenClaims(user_id=sub, username=username)
