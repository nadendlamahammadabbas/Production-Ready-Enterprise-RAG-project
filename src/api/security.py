"""
Enterprise authentication & rate limiting.

Supports three modes via `AUTH_MODE` in settings:
  - "api_key": static Bearer token (`API_KEY`)
  - "ibm_iam": IBM Cloud IAM JWT Bearer token verified via JWKS
  - "hybrid":  accepts either a valid static API key OR a valid IBM IAM JWT
"""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.config import get_settings
from src.ibm.iam_client import CallerIdentity, IBMIAMTokenVerifier
from src.utils.exceptions import AuthError

security_scheme = HTTPBearer(auto_error=False)

_iam_verifier: IBMIAMTokenVerifier | None = None


def get_iam_verifier() -> IBMIAMTokenVerifier:
    global _iam_verifier
    if _iam_verifier is None:
        _iam_verifier = IBMIAMTokenVerifier()
    return _iam_verifier


def verify_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(security_scheme),
) -> CallerIdentity:
    """
    Authenticate incoming Bearer credentials according to `settings.auth_mode`.
    Attaches `request.state.caller_identity` and returns the CallerIdentity.
    """
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    settings = get_settings()
    token = credentials.credentials
    mode = settings.auth_mode.lower()

    if mode in ("api_key", "hybrid") and hmac.compare_digest(token, settings.api_key):
        identity = CallerIdentity(subject="api_key_client", auth_type="api_key")
        request.state.caller_identity = identity
        return identity

    if mode in ("ibm_iam", "hybrid"):
        try:
            identity = get_iam_verifier().verify_token(token)
            request.state.caller_identity = identity
            return identity
        except AuthError as exc:
            if mode == "ibm_iam":
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail=str(exc),
                    headers={"WWW-Authenticate": "Bearer"},
                ) from exc

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or unauthorized credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


class RateLimiter:
    """Thread-safe sliding-window rate limiter (in-memory; use Redis for multi-instance)."""

    def __init__(self, requests_per_minute: int):
        self.limit = requests_per_minute
        self.window_seconds = 60
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_id: str) -> None:
        now = time.time()
        with self._lock:
            window = self._hits[client_id]
            while window and now - window[0] > self.window_seconds:
                window.popleft()
            if len(window) >= self.limit:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Try again shortly.",
                )
            window.append(now)


_rate_limiter: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
    global _rate_limiter
    if _rate_limiter is None:
        settings = get_settings()
        _rate_limiter = RateLimiter(settings.rate_limit_per_minute)
    return _rate_limiter


def enforce_rate_limit(request: Request) -> None:
    limiter = get_rate_limiter()
    identity: CallerIdentity | None = getattr(request.state, "caller_identity", None)
    if identity is not None and identity.auth_type == "ibm_iam":
        client_id = f"iam:{identity.subject}"
    else:
        client_id = request.client.host if request.client else "unknown"
    limiter.check(client_id)


ROLE_PERMISSIONS: dict[str, set[str]] = {
    "admin": {"read", "query", "ingest", "audit", "sql", "admin"},
    "auditor": {"read", "query", "audit", "sql"},
    "finance_manager": {"read", "query", "audit", "sql"},
    "logistics_manager": {"read", "query", "audit", "sql"},
    "viewer": {"read", "query"},
}


def authorize_role(role: str, required_permission: str) -> None:
    """Enforce RBAC permission check, raising HTTP 403 on unauthorized role."""
    perms = ROLE_PERMISSIONS.get(role.lower().strip(), set())
    if required_permission not in perms:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{role}' lacks '{required_permission}' permission.",
        )


def enforce_org_access(caller_org_id: str, target_org_id: str) -> None:
    """Enforce tenant/org isolation, raising HTTP 403 on cross-org access."""
    if caller_org_id != target_org_id and caller_org_id != "global_admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Cross-organization access denied ({caller_org_id} -> {target_org_id}).",
        )
