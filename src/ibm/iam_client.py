"""
IBM Cloud Identity and Access Management (IAM) client and JWT verifier.

Provides two enterprise capabilities:
1. Outbound authentication (`IBMIAMClient`): exchanges an IBM Cloud API key
   for a short-lived IAM Bearer token and caches it thread-safely until just
   before expiration.
2. Inbound token verification (`IBMIAMTokenVerifier`): validates incoming IBM IAM
   JWT Bearer tokens against IBM's JWKS endpoint, enforcing issuer, expiry,
   optional account allowlist, and optional scope checks.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import jwt
import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import get_settings
from src.monitoring.logger import get_logger
from src.monitoring.metrics import IBM_IAM_AUTH_VALIDATIONS, IBM_IAM_TOKEN_REQUESTS
from src.utils.exceptions import AuthError, IBMIntegrationError

logger = get_logger(__name__)


@dataclass(frozen=True)
class CallerIdentity:
    """Normalized identity extracted from API key or IBM IAM JWT."""

    subject: str
    auth_type: str  # "api_key" | "ibm_iam"
    iam_id: str | None = None
    account_id: str | None = None
    scopes: tuple[str, ...] = field(default_factory=tuple)


class IBMIAMClient:
    """Thread-safe IBM Cloud IAM OAuth2 API-key-to-Bearer token client."""

    def __init__(
        self,
        api_key: str | None = None,
        iam_url: str | None = None,
        refresh_buffer_seconds: int | None = None,
        verify_ssl: bool | None = None,
    ):
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.ibm_cloud_api_key
        self.iam_url = iam_url or settings.ibm_iam_url
        self.refresh_buffer_seconds = (
            refresh_buffer_seconds
            if refresh_buffer_seconds is not None
            else settings.ibm_iam_token_refresh_buffer_seconds
        )
        self.verify_ssl = settings.ibm_iam_verify_ssl if verify_ssl is None else verify_ssl

        self._lock = threading.RLock()
        self._access_token: str | None = None
        self._expires_at: float = 0.0

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def get_token(self, force_refresh: bool = False) -> str:
        """Return a valid IBM IAM Bearer token, refreshing if expired or near expiry."""
        if not self.is_configured:
            raise IBMIntegrationError(
                "IBM_CLOUD_API_KEY is not configured; cannot acquire IBM IAM token."
            )

        with self._lock:
            now = time.time()
            if (
                not force_refresh
                and self._access_token is not None
                and now < (self._expires_at - self.refresh_buffer_seconds)
            ):
                return self._access_token

            token_data = self._request_token()
            self._access_token = token_data["access_token"]
            if "expiration" in token_data:
                self._expires_at = float(token_data["expiration"])
            else:
                expires_in = float(token_data.get("expires_in", 3600))
                self._expires_at = now + expires_in
            return self._access_token

    def get_auth_headers(self, force_refresh: bool = False) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.get_token(force_refresh=force_refresh)}"}

    def invalidate(self) -> None:
        with self._lock:
            self._access_token = None
            self._expires_at = 0.0

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
        retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
        reraise=True,
    )
    def _request_token(self) -> dict[str, Any]:
        try:
            resp = requests.post(
                self.iam_url,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                },
                data={
                    "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                    "apikey": self.api_key,
                },
                timeout=15,
                verify=self.verify_ssl,
            )
            resp.raise_for_status()
            payload = resp.json()
            if "access_token" not in payload:
                raise IBMIntegrationError("IBM IAM response missing 'access_token'.")
            IBM_IAM_TOKEN_REQUESTS.labels(status="success").inc()
            logger.info("ibm_iam_token_acquired", expires_in=payload.get("expires_in"))
            return payload
        except requests.HTTPError as exc:
            IBM_IAM_TOKEN_REQUESTS.labels(status="http_error").inc()
            logger.error(
                "ibm_iam_token_http_error",
                status_code=exc.response.status_code if exc.response else None,
            )
            raise IBMIntegrationError(f"IBM IAM token exchange failed: {exc}") from exc
        except Exception as exc:
            IBM_IAM_TOKEN_REQUESTS.labels(status="error").inc()
            logger.error("ibm_iam_token_error", error=str(exc))
            raise IBMIntegrationError(f"IBM IAM token exchange error: {exc}") from exc


class IBMIAMTokenVerifier:
    """Verifies inbound IBM IAM JWT Bearer tokens via JWKS."""

    def __init__(
        self,
        jwks_url: str | None = None,
        issuer: str | None = None,
        allowed_accounts: list[str] | None = None,
        required_scope: str | None = None,
        jwk_client: Any | None = None,
    ):
        settings = get_settings()
        self.jwks_url = jwks_url or settings.ibm_iam_jwks_url
        self.issuer = issuer or settings.ibm_iam_issuer
        if allowed_accounts is not None:
            self.allowed_accounts = {a.strip() for a in allowed_accounts if a.strip()}
        else:
            self.allowed_accounts = {
                a.strip() for a in settings.ibm_iam_allowed_accounts.split(",") if a.strip()
            }
        self.required_scope = (
            required_scope
            if required_scope is not None
            else settings.ibm_iam_required_scope.strip()
        )
        self._jwk_client = jwk_client or jwt.PyJWKClient(self.jwks_url, cache_keys=True)

    def verify_token(self, token: str) -> CallerIdentity:
        """Decode and validate an IBM IAM JWT, returning a CallerIdentity."""
        try:
            signing_key = self._jwk_client.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                issuer=self.issuer,
                options={"verify_aud": False},
            )
        except jwt.ExpiredSignatureError as exc:
            IBM_IAM_AUTH_VALIDATIONS.labels(status="expired").inc()
            raise AuthError("IBM IAM token has expired.") from exc
        except jwt.InvalidTokenError as exc:
            IBM_IAM_AUTH_VALIDATIONS.labels(status="invalid").inc()
            raise AuthError(f"Invalid IBM IAM token: {exc}") from exc
        except Exception as exc:
            IBM_IAM_AUTH_VALIDATIONS.labels(status="error").inc()
            raise AuthError(f"IBM IAM token verification failed: {exc}") from exc

        account_info = claims.get("account") or {}
        account_id = account_info.get("bss") if isinstance(account_info, dict) else None

        if self.allowed_accounts and account_id not in self.allowed_accounts:
            IBM_IAM_AUTH_VALIDATIONS.labels(status="forbidden_account").inc()
            raise AuthError("IBM IAM account is not authorized for this service.")

        raw_scope = claims.get("scope", "")
        scopes = tuple(s for s in str(raw_scope).split() if s)
        if self.required_scope and self.required_scope not in scopes:
            IBM_IAM_AUTH_VALIDATIONS.labels(status="insufficient_scope").inc()
            raise AuthError(f"Missing required IBM IAM scope '{self.required_scope}'.")

        IBM_IAM_AUTH_VALIDATIONS.labels(status="success").inc()
        return CallerIdentity(
            subject=str(claims.get("sub") or claims.get("iam_id") or "unknown"),
            auth_type="ibm_iam",
            iam_id=claims.get("iam_id"),
            account_id=account_id,
            scopes=scopes,
        )
