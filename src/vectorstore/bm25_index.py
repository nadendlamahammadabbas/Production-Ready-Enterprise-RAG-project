"""
BM25 keyword index. Complements dense vector search — critical for
enterprise RAG where exact terms (product codes, error codes, acronyms,
person names) matter and embeddings alone often miss them.
"""

from __future__ import annotations

import pickle
import re
import threading

from rank_bm25 import BM25Okapi

from src.config import get_settings
from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self, namespace: str = "default"):
        settings = get_settings()
        self.namespace = namespace
        self.index_dir = settings.vector_index_dir / namespace
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.index_dir / "bm25.pkl"
        self._lock = threading.Lock()

        self.chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None

        self._load()

    def _load(self) -> None:
        if self.path.exists():
            with open(self.path, "rb") as f:
                state = pickle.load(f)
            self.chunks = state["chunks"]
            self._bm25 = state["bm25"]
            logger.info("bm25_index_loaded", namespace=self.namespace, size=len(self.chunks))

    def save(self) -> None:
        with self._lock, open(self.path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "bm25": self._bm25}, f)

    def rebuild(self, chunks: list[Chunk]) -> None:
        """BM25 has no incremental-add API — rebuild corpus on ingestion batches."""
        with self._lock:
            self.chunks = chunks
            tokenized = [_tokenize(c.text) for c in chunks]
            self._bm25 = BM25Okapi(tokenized) if tokenized else None
        logger.info("bm25_index_rebuilt", namespace=self.namespace, size=len(chunks))

    def search(self, query: str, top_k: int = 20) -> list[tuple[Chunk, float]]:
        if self._bm25 is None or not self.chunks:
            return []
        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        return [(c, float(s)) for c, s in ranked[:top_k] if s > 0]
