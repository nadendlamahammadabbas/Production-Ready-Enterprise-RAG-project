"""
Caches full query responses keyed on (namespace, normalized query).
Cuts LLM cost/latency for repeated questions — common in enterprise FAQ-style
usage. Designed to fail open: if Redis is down, the system falls back to
live generation rather than erroring out.
"""

from __future__ import annotations

import hashlib
import json

import redis

from src.config import get_settings
from src.monitoring.logger import get_logger
from src.monitoring.metrics import CACHE_HITS, CACHE_MISSES

logger = get_logger(__name__)


class QueryCache:
    def __init__(self):
        settings = get_settings()
        self.enabled = settings.enable_cache
        self.ttl = settings.cache_ttl_seconds
        self._client: redis.Redis | None = None
        if self.enabled:
            try:
                self._client = redis.from_url(settings.redis_url, socket_connect_timeout=2)
                self._client.ping()
            except Exception as e:
                logger.warning("redis_unavailable_disabling_cache", error=str(e))
                self._client = None

    @staticmethod
    def _key(namespace: str, query: str) -> str:
        normalized = query.strip().lower()
        digest = hashlib.sha256(normalized.encode()).hexdigest()
        return f"rag:cache:{namespace}:{digest}"

    def get(self, namespace: str, query: str) -> dict | None:
        if not self._client:
            return None
        try:
            raw = self._client.get(self._key(namespace, query))
        except Exception as e:
            logger.warning("cache_get_failed", error=str(e))
            return None
        if isinstance(raw, (str, bytes, bytearray)):
            CACHE_HITS.inc()
            return json.loads(raw)
        CACHE_MISSES.inc()
        return None

    def set(self, namespace: str, query: str, response: dict) -> None:
        if not self._client:
            return
        try:
            self._client.setex(self._key(namespace, query), self.ttl, json.dumps(response))
        except Exception as e:
            logger.warning("cache_set_failed", error=str(e))

    def invalidate_namespace(self, namespace: str) -> None:
        """Call after re-ingestion so stale cached answers aren't served."""
        if not self._client:
            return
        try:
            for key in self._client.scan_iter(f"rag:cache:{namespace}:*"):
                self._client.delete(key)
        except Exception as e:
            logger.warning("cache_invalidate_failed", error=str(e))
