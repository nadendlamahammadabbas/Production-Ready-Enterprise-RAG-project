"""
In-process semantic query cache using normalized embedding cosine similarity.

Catches paraphrased repeated queries that miss the exact-match Redis cache,
avoiding redundant retrieval + LLM generation calls.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.config import get_settings
from src.monitoring.metrics import CACHE_HITS, CACHE_MISSES


@dataclass
class _SemanticEntry:
    embedding: np.ndarray
    response: dict[str, Any]
    expires_at: float


class SemanticCache:
    def __init__(
        self,
        threshold: float | None = None,
        ttl_seconds: int | None = None,
        max_entries_per_ns: int = 256,
    ):
        settings = get_settings()
        self.enabled = settings.enable_semantic_cache
        self.threshold = threshold if threshold is not None else settings.semantic_cache_threshold
        self.ttl = ttl_seconds if ttl_seconds is not None else settings.cache_ttl_seconds
        self.max_entries = max_entries_per_ns
        self._entries: dict[str, deque[_SemanticEntry]] = defaultdict(deque)
        self._lock = threading.Lock()

    @staticmethod
    def _cache_key(namespace: str, data_version: str = "v1", role: str = "general") -> str:
        return f"{namespace}::{data_version}::{role}"

    def get(
        self,
        namespace: str,
        query_embedding: np.ndarray,
        data_version: str = "v1",
        role: str = "general",
    ) -> dict[str, Any] | None:
        if not self.enabled or query_embedding.size == 0:
            return None

        key = self._cache_key(namespace, data_version=data_version, role=role)
        now = time.time()
        norm_q = self._normalize(query_embedding)
        best_score = -1.0
        best_resp: dict[str, Any] | None = None

        with self._lock:
            entries = self._entries.get(key)
            if not entries:
                CACHE_MISSES.inc()
                return None

            # Prune expired entries
            while entries and entries[0].expires_at <= now:
                entries.popleft()

            for entry in entries:
                if entry.expires_at <= now:
                    continue
                if entry.embedding.shape != norm_q.shape:
                    continue
                score = float(np.dot(norm_q, entry.embedding))
                if score >= self.threshold and score > best_score:
                    best_score = score
                    best_resp = entry.response

        if best_resp is not None:
            CACHE_HITS.inc()
            return copy.deepcopy(best_resp)

        CACHE_MISSES.inc()
        return None

    def set(
        self,
        namespace: str,
        query_embedding: np.ndarray,
        response: dict[str, Any],
        data_version: str = "v1",
        role: str = "general",
    ) -> None:
        if not self.enabled or query_embedding.size == 0:
            return
        key = self._cache_key(namespace, data_version=data_version, role=role)
        norm_q = self._normalize(query_embedding)
        entry = _SemanticEntry(
            embedding=norm_q,
            response=copy.deepcopy(response),
            expires_at=time.time() + self.ttl,
        )
        with self._lock:
            entries = self._entries[key]
            entries.append(entry)
            while len(entries) > self.max_entries:
                entries.popleft()

    def invalidate_namespace(self, namespace: str) -> None:
        with self._lock:
            prefix = f"{namespace}::"
            to_remove = [k for k in self._entries if k == namespace or k.startswith(prefix)]
            for k in to_remove:
                self._entries.pop(k, None)

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype="float32").ravel()
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
