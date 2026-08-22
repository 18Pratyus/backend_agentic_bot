"""Confirms Python-side verification actually accepts tokens shaped the way
Next.js's jose SignJWT produces them (HS256, {sub, username} payload)."""

import jwt as pyjwt
import pytest

from core.jwt_verify import TokenInvalidError, decode_access_token


def test_decodes_token_signed_like_nextjs():
    token = pyjwt.encode(
        {"sub": "user-123", "username": "alice"}, "test-secret-value", algorithm="HS256"
    )

    claims = decode_access_token(token)

    assert claims.user_id == "user-123"
    assert claims.username == "alice"


def test_rejects_token_with_wrong_secret():
    token = pyjwt.encode({"sub": "user-123", "username": "alice"}, "wrong-secret", algorithm="HS256")

    with pytest.raises(TokenInvalidError):
        decode_access_token(token)


def test_rejects_token_missing_username_claim():
    token = pyjwt.encode({"sub": "user-123"}, "test-secret-value", algorithm="HS256")

    with pytest.raises(TokenInvalidError):
        decode_access_token(token)
