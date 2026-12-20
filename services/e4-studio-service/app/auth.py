"""User identity for E4: verifies the access JWT issued by E1 (HS256, shared JWT_SECRET) with the standard library.

Modes (decided at import from the environment):
- JWT_SECRET unset            -> tokens cannot be verified: every request acts as the dev user (warned at startup).
- JWT_SECRET set              -> a Bearer token, when present, must be a valid access token (else 401); its `sub` is the actor.
- JWT_SECRET set + E4_REQUIRE_AUTH=1 -> a valid token is mandatory on every route except health checks.
Browsers cannot set headers on EventSource, so the SSE route also accepts ?access_token=.
"""
import base64
import contextvars
import hashlib
import hmac
import json
import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

ISSUER = "e1-data-service"
DEV_USER = "u_dev1"
SECRET = os.getenv("JWT_SECRET", "").encode()
REQUIRE_AUTH = os.getenv("E4_REQUIRE_AUTH", "").lower() in ("1", "true", "yes")
PUBLIC_PREFIXES = ("/health", "/docs", "/openapi.json")

_user: contextvars.ContextVar[str] = contextvars.ContextVar("e4_user", default=DEV_USER)


def current_user() -> str:
    return _user.get()


def set_user(user_id: str) -> contextvars.Token:
    return _user.set(user_id)


def reset_user(token: contextvars.Token) -> None:
    _user.reset(token)


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def verify_access(token: Optional[str], secret: bytes = b"") -> Optional[Dict[str, Any]]:
    """Claims of a valid, unexpired access token signed with the shared secret, else None."""
    secret = secret or SECRET
    try:
        head, body, sig = (token or "").split(".")
        expected = base64.urlsafe_b64encode(hmac.new(secret, f"{head}.{body}".encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
        if not secret or not hmac.compare_digest(sig, expected) or json.loads(_unb64(head)).get("alg") != "HS256":
            return None
        claims = json.loads(_unb64(body))
    except (ValueError, TypeError):
        return None
    if claims.get("typ") != "access" or claims.get("iss") != ISSUER or claims.get("exp", 0) < time.time() or not claims.get("sub"):
        return None
    return claims


def bearer_of(headers: Any, query: Any) -> Optional[str]:
    h = headers.get("authorization") or ""
    if h.lower().startswith("bearer "):
        return h[7:].strip()
    return query.get("access_token")
