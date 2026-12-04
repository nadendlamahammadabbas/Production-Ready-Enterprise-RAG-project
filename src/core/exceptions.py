"""Canonical core exceptions module (re-exports from src.utils.exceptions)."""

from src.utils.exceptions import (
    AuthError,
    CacheError,
    ChunkingError,
    DocumentLoadError,
    EmbeddingError,
    GenerationError,
    IBMIntegrationError,
    RAGBaseException,
    RetrievalError,
    VectorStoreError,
)

__all__ = [
    "RAGBaseException",
    "DocumentLoadError",
    "ChunkingError",
    "EmbeddingError",
    "VectorStoreError",
    "RetrievalError",
    "GenerationError",
    "CacheError",
    "AuthError",
    "IBMIntegrationError",
]
