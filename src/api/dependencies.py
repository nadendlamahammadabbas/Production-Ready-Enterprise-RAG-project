"""Shared FastAPI dependencies (pipeline registry, SQLite storage, user isolation)."""

from __future__ import annotations

import re

from src.config import get_settings
from src.ibm.iam_client import CallerIdentity
from src.pipeline.rag_pipeline import RAGPipeline
from src.storage.database import SQLiteStorage

_pipelines: dict[str, RAGPipeline] = {}
_storage: SQLiteStorage | None = None


def get_pipeline(namespace: str = "default") -> RAGPipeline:
    if namespace not in _pipelines:
        _pipelines[namespace] = RAGPipeline(namespace=namespace)
    return _pipelines[namespace]


def get_storage() -> SQLiteStorage:
    global _storage
    if _storage is None:
        _storage = SQLiteStorage()
    return _storage


def resolve_namespace(requested_namespace: str, identity: CallerIdentity) -> str:
    """Enforce per-user document isolation when `enforce_user_isolation` is enabled."""
    settings = get_settings()
    if not settings.enforce_user_isolation:
        return requested_namespace
    safe_sub = re.sub(r"[^a-zA-Z0-9_-]", "_", identity.subject)
    return f"{safe_sub}__{requested_namespace}"
