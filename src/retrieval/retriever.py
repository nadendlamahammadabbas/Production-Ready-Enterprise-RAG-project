"""
Orchestrates the full retrieval stage:
  1. Dense vector search (semantic similarity)
  2. BM25 keyword search (lexical/exact-match)
  3. Score fusion: Reciprocal Rank Fusion (RRF, default) or weighted min-max blending
  4. Optional cross-encoder rerank on the fused candidate set + relevance floor
"""

from __future__ import annotations

import time

from src.config import get_settings
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger
from src.monitoring.metrics import RETRIEVAL_LATENCY
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.exceptions import RetrievalError
from src.vectorstore.base import BaseVectorStore
from src.vectorstore.bm25_index import BM25Index
from src.vectorstore.factory import get_vector_store

logger = get_logger(__name__)


def _normalize(scores: list[float]) -> list[float]:
    if not scores:
        return scores
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


class HybridRetriever:
    def __init__(
        self,
        namespace: str = "default",
        vector_store: BaseVectorStore | None = None,
        bm25_index: BM25Index | None = None,
    ):
        settings = get_settings()
        self.namespace = namespace
        self.settings = settings
        self.embedder = SentenceTransformerEmbedder.get_singleton()
        # Reuse caller-owned indexes when provided so live ingestions are immediately searchable
        self.vector_store: BaseVectorStore = vector_store or get_vector_store(namespace=namespace)
        self.bm25_index = bm25_index or BM25Index(namespace=namespace)
        self.reranker = CrossEncoderReranker.get_singleton() if settings.use_reranker else None

    def retrieve(self, query: str, top_k: int | None = None) -> list[tuple[Chunk, float]]:
        """Returns final ranked (chunk, score) list ready for the LLM prompt."""
        clean_query = " ".join(query.split())
        if not clean_query:
            return []

        top_k = top_k or self.settings.top_k_final
        start = time.perf_counter()

        try:
            query_embedding = self.embedder.embed_query(clean_query)
            vector_results = self.vector_store.search(
                query_embedding, top_k=self.settings.top_k_vector
            )
            bm25_results = self.bm25_index.search(clean_query, top_k=self.settings.top_k_bm25)
        except Exception as e:
            raise RetrievalError(f"Retrieval failed: {e}") from e

        fused = self._fuse(vector_results, bm25_results)

        if self.reranker and fused:
            candidates = [c for c, _ in fused]
            reranked = self.reranker.rerank(clean_query, candidates, top_k=top_k)
            min_score = self.settings.min_relevance_score
            filtered = [(c, s) for c, s in reranked if s >= min_score]
            result = filtered if filtered else reranked[:1]
            RETRIEVAL_LATENCY.observe(time.perf_counter() - start)
            return result

        RETRIEVAL_LATENCY.observe(time.perf_counter() - start)
        return fused[:top_k]

    def _fuse(
        self,
        vector_results: list[tuple[Chunk, float]],
        bm25_results: list[tuple[Chunk, float]],
    ) -> list[tuple[Chunk, float]]:
        if self.settings.fusion_method.lower() == "weighted":
            return self._fuse_weighted(vector_results, bm25_results)
        return self._fuse_rrf(vector_results, bm25_results)

    def _fuse_rrf(
        self,
        vector_results: list[tuple[Chunk, float]],
        bm25_results: list[tuple[Chunk, float]],
    ) -> list[tuple[Chunk, float]]:
        """Reciprocal Rank Fusion (weighted by hybrid_alpha)."""
        alpha = self.settings.hybrid_alpha
        k = self.settings.rrf_k

        fused_scores: dict[str, float] = {}
        chunk_by_id: dict[str, Chunk] = {}

        for rank, (chunk, _) in enumerate(vector_results, start=1):
            fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + alpha * (
                1.0 / (k + rank)
            )
            chunk_by_id[chunk.chunk_id] = chunk

        for rank, (chunk, _) in enumerate(bm25_results, start=1):
            fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + (1.0 - alpha) * (
                1.0 / (k + rank)
            )
            chunk_by_id[chunk.chunk_id] = chunk

        ranked_ids = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return [(chunk_by_id[cid], score) for cid, score in ranked_ids]

    def _fuse_weighted(
        self,
        vector_results: list[tuple[Chunk, float]],
        bm25_results: list[tuple[Chunk, float]],
    ) -> list[tuple[Chunk, float]]:
        alpha = self.settings.hybrid_alpha

        vec_scores = _normalize([s for _, s in vector_results])
        bm25_scores = _normalize([s for _, s in bm25_results])

        fused_scores: dict[str, float] = {}
        chunk_by_id: dict[str, Chunk] = {}

        for (chunk, _), norm_score in zip(vector_results, vec_scores):
            fused_scores[chunk.chunk_id] = (
                fused_scores.get(chunk.chunk_id, 0.0) + alpha * norm_score
            )
            chunk_by_id[chunk.chunk_id] = chunk

        for (chunk, _), norm_score in zip(bm25_results, bm25_scores):
            fused_scores[chunk.chunk_id] = (
                fused_scores.get(chunk.chunk_id, 0.0) + (1.0 - alpha) * norm_score
            )
            chunk_by_id[chunk.chunk_id] = chunk

        ranked_ids = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return [(chunk_by_id[cid], score) for cid, score in ranked_ids]
