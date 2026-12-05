"""
Orchestrates the full high-accuracy retrieval stage:
  1. Query understanding (history rewrite, toggleable multi-query & HyDE)
  2. Dense vector search + BM25 keyword search (with metadata filtering)
  3. Multi-list Reciprocal Rank Fusion (RRF) or weighted min-max blending
  4. Cross-encoder reranking with strict relevance-threshold abstention
  5. Optional parent-child context expansion & deduplication
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from src.config import get_settings
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger
from src.monitoring.metrics import RETRIEVAL_LATENCY
from src.retrieval.query_processor import QueryProcessor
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


def _matches_filters(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        actual = chunk.metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


class HybridRetriever:
    def __init__(
        self,
        namespace: str = "default",
        vector_store: BaseVectorStore | None = None,
        bm25_index: BM25Index | None = None,
        query_processor: QueryProcessor | None = None,
    ):
        settings = get_settings()
        self.namespace = namespace
        self.settings = settings
        self.embedder = SentenceTransformerEmbedder.get_singleton()
        self.vector_store: BaseVectorStore = vector_store or get_vector_store(namespace=namespace)
        self.bm25_index = bm25_index or BM25Index(namespace=namespace)
        self.reranker = CrossEncoderReranker.get_singleton() if settings.use_reranker else None
        self.query_processor = query_processor or QueryProcessor()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        chat_history: list[dict[str, str]] | None = None,
        filters: dict[str, Any] | None = None,
        enable_rewrite: bool | None = None,
        enable_multi_query: bool | None = None,
        enable_hyde: bool | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Returns final ranked (chunk, score) list ready for the LLM prompt."""
        processed = self.query_processor.process(
            query,
            chat_history=chat_history,
            enable_rewrite=enable_rewrite,
            enable_multi_query=enable_multi_query,
            enable_hyde=enable_hyde,
        )
        if not processed.standalone_query:
            return []

        top_k = top_k or self.settings.top_k_final
        start = time.perf_counter()

        # Fetch a wider pool when metadata filters are active so post-filtering has enough hits
        fetch_multiplier = 3 if filters else 1
        vec_k = self.settings.top_k_vector * fetch_multiplier
        bm25_k = self.settings.top_k_bm25 * fetch_multiplier

        ranked_vector_lists: list[list[tuple[Chunk, float]]] = []
        ranked_bm25_lists: list[list[tuple[Chunk, float]]] = []

        try:
            for q in processed.search_queries:
                q_emb = self.embedder.embed_query(q)
                v_hits = [
                    (c, s)
                    for c, s in self.vector_store.search(q_emb, top_k=vec_k)
                    if _matches_filters(c, filters)
                ]
                b_hits = [
                    (c, s)
                    for c, s in self.bm25_index.search(q, top_k=bm25_k)
                    if _matches_filters(c, filters)
                ]
                ranked_vector_lists.append(v_hits)
                ranked_bm25_lists.append(b_hits)

            if processed.hyde_document:
                hyde_emb = self.embedder.embed_query(processed.hyde_document)
                hyde_hits = [
                    (c, s)
                    for c, s in self.vector_store.search(hyde_emb, top_k=vec_k)
                    if _matches_filters(c, filters)
                ]
                ranked_vector_lists.append(hyde_hits)
        except Exception as e:
            raise RetrievalError(f"Retrieval failed: {e}") from e

        fused = self._fuse_many(ranked_vector_lists, ranked_bm25_lists)
        if not fused:
            RETRIEVAL_LATENCY.observe(time.perf_counter() - start)
            return []

        if self.reranker:
            candidates = [c for c, _ in fused]
            reranked = self.reranker.rerank(processed.standalone_query, candidates, top_k=top_k)
            min_score = self.settings.min_relevance_score
            filtered = [(c, s) for c, s in reranked if s >= min_score]
            if not filtered:
                if self.settings.abstain_on_low_relevance:
                    logger.info(
                        "retrieval_abstained_low_relevance",
                        namespace=self.namespace,
                        best_score=reranked[0][1] if reranked else None,
                        threshold=min_score,
                    )
                    RETRIEVAL_LATENCY.observe(time.perf_counter() - start)
                    return []
                filtered = reranked[:1]
            final = filtered
        else:
            final = fused[:top_k]

        if self.settings.expand_parent_context:
            final = self._expand_parent_context(final)

        RETRIEVAL_LATENCY.observe(time.perf_counter() - start)
        return final

    @staticmethod
    def _expand_parent_context(ranked: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
        """Deduplicate by parent_id and expand child text to parent_text when available."""
        seen_parents: set[str] = set()
        expanded: list[tuple[Chunk, float]] = []
        for chunk, score in ranked:
            parent_id = chunk.metadata.get("parent_id")
            parent_text = chunk.metadata.get("parent_text")
            if parent_id and parent_text:
                if parent_id in seen_parents:
                    continue
                seen_parents.add(parent_id)
                expanded.append((replace(chunk, text=parent_text), score))
            else:
                expanded.append((chunk, score))
        return expanded

    def _fuse(
        self,
        vector_results: list[tuple[Chunk, float]],
        bm25_results: list[tuple[Chunk, float]],
    ) -> list[tuple[Chunk, float]]:
        return self._fuse_many([vector_results], [bm25_results])

    def _fuse_many(
        self,
        vector_lists: list[list[tuple[Chunk, float]]],
        bm25_lists: list[list[tuple[Chunk, float]]],
    ) -> list[tuple[Chunk, float]]:
        if self.settings.fusion_method.lower() == "weighted":
            return self._fuse_weighted(
                vector_lists[0] if vector_lists else [],
                bm25_lists[0] if bm25_lists else [],
            )
        return self._fuse_rrf_many(vector_lists, bm25_lists)

    def _fuse_rrf_many(
        self,
        vector_lists: list[list[tuple[Chunk, float]]],
        bm25_lists: list[list[tuple[Chunk, float]]],
    ) -> list[tuple[Chunk, float]]:
        """Multi-list Reciprocal Rank Fusion weighted by hybrid_alpha."""
        alpha = self.settings.hybrid_alpha
        k = self.settings.rrf_k

        fused_scores: dict[str, float] = {}
        chunk_by_id: dict[str, Chunk] = {}

        vec_weight = alpha / max(len(vector_lists), 1)
        bm25_weight = (1.0 - alpha) / max(len(bm25_lists), 1)

        for v_list in vector_lists:
            for rank, (chunk, _) in enumerate(v_list, start=1):
                fused_scores[chunk.chunk_id] = fused_scores.get(
                    chunk.chunk_id, 0.0
                ) + vec_weight * (1.0 / (k + rank))
                chunk_by_id[chunk.chunk_id] = chunk

        for b_list in bm25_lists:
            for rank, (chunk, _) in enumerate(b_list, start=1):
                fused_scores[chunk.chunk_id] = fused_scores.get(
                    chunk.chunk_id, 0.0
                ) + bm25_weight * (1.0 / (k + rank))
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
