"""
Cross-encoder reranking. Bi-encoder (embedding) retrieval is fast but
approximate; a cross-encoder scores (query, chunk) pairs jointly and is
far more accurate — used here as a second-stage filter on a small
candidate set (cheap because top_k is small, e.g. 20-40 candidates).
"""

from __future__ import annotations

import time

from sentence_transformers import CrossEncoder

from src.config import get_settings
from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger
from src.monitoring.metrics import RERANK_LATENCY

logger = get_logger(__name__)


class CrossEncoderReranker:
    _instance: CrossEncoderReranker | None = None

    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.rerank_model_name
        self.model = CrossEncoder(self.model_name)

    @classmethod
    def get_singleton(cls) -> CrossEncoderReranker:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def rerank(
        self, query: str, candidates: list[Chunk], top_k: int = 5
    ) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        start = time.perf_counter()
        pairs = [[query, c.text] for c in candidates]
        scores = self.model.predict(pairs)
        RERANK_LATENCY.observe(time.perf_counter() - start)

        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [(c, float(s)) for c, s in ranked[:top_k]]
