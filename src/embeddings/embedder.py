"""
Wraps a sentence-transformers model. Kept behind an interface so the
backend can be swapped (e.g. for a hosted embedding API) without touching
any downstream code.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import get_settings
from src.monitoring.logger import get_logger
from src.monitoring.metrics import EMBEDDING_LATENCY
from src.utils.exceptions import EmbeddingError

logger = get_logger(__name__)


class BaseEmbedder(ABC):
    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray: ...

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray: ...


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local, open-source embedding model — no external API dependency or cost."""

    _instance: SentenceTransformerEmbedder | None = None

    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model_name
        self.batch_size = settings.embedding_batch_size
        try:
            self.model = SentenceTransformer(self.model_name)
        except Exception as e:
            raise EmbeddingError(f"Failed to load embedding model '{self.model_name}': {e}") from e

    @classmethod
    def get_singleton(cls) -> SentenceTransformerEmbedder:
        """Loading the model is expensive (~seconds); reuse one instance process-wide."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.array([])
        start = time.perf_counter()
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,  # so cosine sim == dot product
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as e:
            raise EmbeddingError(f"Embedding computation failed: {e}") from e
        finally:
            EMBEDDING_LATENCY.observe(time.perf_counter() - start)
        return np.asarray(embeddings, dtype="float32")

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]
