"""Passwords (PBKDF2) and signed tokens (JWT HS256) with the standard library only.

JWT_SECRET is shared with the services that verify tokens. When it is not set, a random secret is
generated per process: tokens then stop working after a restart (fine in development only).
"""
import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

ISSUER = "e1-data-service"
ACCESS_TTL_S = int(os.getenv("JWT_ACCESS_TTL_S", "3600"))
REFRESH_TTL_S = int(os.getenv("JWT_REFRESH_TTL_S", str(7 * 24 * 3600)))
PBKDF2_ITERATIONS = 200_000

_SECRET = os.getenv("JWT_SECRET", "").encode()
if not _SECRET:
    logger.warning("JWT_SECRET is not set: using a random secret, tokens will not survive a restart.")
    _SECRET = secrets.token_bytes(32)


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), PBKDF2_ITERATIONS).hex()
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iterations, salt, digest = stored.split("$")
    except ValueError:
        return False
    got = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), int(iterations)).hex()
    return hmac.compare_digest(got, digest)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def issue(user_id: str, email: str, kind: str) -> str:
    now = int(time.time())
    claims = {"sub": user_id, "email": email, "typ": kind, "iss": ISSUER, "iat": now,
              "exp": now + (ACCESS_TTL_S if kind == "access" else REFRESH_TTL_S), "jti": secrets.token_hex(8)}
    head = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    body = _b64(json.dumps(claims, separators=(",", ":")).encode())
    sig = _b64(hmac.new(_SECRET, f"{head}.{body}".encode(), hashlib.sha256).digest())
    return f"{head}.{body}.{sig}"


def verify(token: Optional[str], kind: str) -> Optional[Dict[str, Any]]:
    """Claims of a valid, unexpired token of this kind, else None."""
    try:
        head, body, sig = (token or "").split(".")
        expected = _b64(hmac.new(_SECRET, f"{head}.{body}".encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected) or json.loads(_unb64(head)).get("alg") != "HS256":
            return None
        claims = json.loads(_unb64(body))
    except (ValueError, TypeError):
        return None
    if claims.get("typ") != kind or claims.get("iss") != ISSUER or claims.get("exp", 0) < time.time():
        return None
    return claims
