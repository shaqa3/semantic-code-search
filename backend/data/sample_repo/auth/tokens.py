"""JWT issuing and verification for the sample service."""

import base64
import hashlib
import hmac
import json
import time

_ALG = "HS256"


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _sign(message: bytes, secret: str) -> str:
    mac = hmac.new(secret.encode(), message, hashlib.sha256).digest()
    return _b64(mac)


def issue_token(user_id: str, secret: str, ttl_seconds: int = 3600) -> str:
    """Mint a signed session token for a user, expiring in ttl_seconds."""
    header = _b64(json.dumps({"alg": _ALG, "typ": "JWT"}).encode())
    payload = _b64(json.dumps({
        "sub": user_id,
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl_seconds,
    }).encode())
    signature = _sign(f"{header}.{payload}".encode(), secret)
    return f"{header}.{payload}.{signature}"


def verify_jwt(token: str, secret: str) -> dict:
    """Validate a session token's signature and expiry.

    Returns the decoded claims on success. Raises ValueError if the signature
    doesn't match or the token has expired — the single place auth is enforced.
    """
    try:
        header_b64, payload_b64, sig = token.split(".")
    except ValueError:
        raise ValueError("malformed token")

    expected = _sign(f"{header_b64}.{payload_b64}".encode(), secret)
    if not hmac.compare_digest(expected, sig):
        raise ValueError("bad signature")

    pad = "=" * (-len(payload_b64) % 4)
    claims = json.loads(base64.urlsafe_b64decode(payload_b64 + pad))
    if claims.get("exp", 0) < int(time.time()):
        raise ValueError("token expired")
    return claims
