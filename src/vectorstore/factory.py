"""Vector store factory so backends (FAISS, Qdrant, Chroma) are swappable via config."""

from __future__ import annotations

from src.config import get_settings
from src.vectorstore.base import BaseVectorStore
from src.vectorstore.vector_store import FAISSVectorStore


def get_vector_store(namespace: str = "default", dim: int | None = None) -> BaseVectorStore:
    settings = get_settings()
    backend = settings.vector_store_backend.lower()
    if backend == "faiss":
        return FAISSVectorStore(namespace=namespace, dim=dim)
    if backend in ("qdrant", "chroma"):
        raise NotImplementedError(
            f"Vector store backend '{backend}' requires optional client setup; "
            f"use 'faiss' or plug in a custom BaseVectorStore implementation."
        )
    raise ValueError(f"Unknown VECTOR_STORE_BACKEND '{backend}'.")
