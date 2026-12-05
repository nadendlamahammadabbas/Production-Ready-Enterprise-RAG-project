"""
Phase 3 tests: QueryProcessor (history rewrite, multi-query, HyDE),
metadata filtering, strict relevance-threshold abstention, and parent-context expansion.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from src.ingestion.chunker import Chunk
from src.retrieval.query_processor import QueryProcessor
from src.retrieval.retriever import HybridRetriever


class TestQueryProcessor:
    def test_heuristic_followup_rewrite_and_llm_rewrite(self):
        qp = QueryProcessor()
        history = [
            {"role": "user", "content": "Tell me about IBM Watson Orchestrate pricing"},
            {"role": "assistant", "content": "It uses capacity-based tiers."},
        ]
        pq = qp.process("What about its SLA?", chat_history=history, enable_rewrite=True)
        assert "Watson" in pq.standalone_query
        assert "Orchestrate" in pq.standalone_query

        qp_llm = QueryProcessor(llm_fn=lambda p: "IBM Watson Orchestrate SLA guarantees")
        pq_llm = qp_llm.process("What about its SLA?", chat_history=history, enable_rewrite=True)
        assert pq_llm.standalone_query == "IBM Watson Orchestrate SLA guarantees"

    def test_multi_query_and_hyde(self):
        qp = QueryProcessor()
        pq = qp.process(
            "What is the enterprise refund policy?",
            enable_multi_query=True,
            enable_hyde=False,
        )
        assert len(pq.search_queries) >= 2

        qp_llm = QueryProcessor(
            llm_fn=lambda p: "Hypothetical passage explaining 30-day enterprise refund."
        )
        pq_hyde = qp_llm.process("Refund policy?", enable_hyde=True)
        assert pq_hyde.hyde_document is not None
        assert "30-day" in pq_hyde.hyde_document


class TestHybridRetrieverPhase3:
    def _make_retriever(
        self,
        chunks: list[Chunk],
        rerank_scores: list[float],
        min_relevance_score: float = 0.0,
        abstain: bool = True,
        expand_parent: bool = True,
    ) -> HybridRetriever:
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.namespace = "test"
        retriever.settings = SimpleNamespace(
            top_k_vector=10,
            top_k_bm25=10,
            top_k_final=5,
            hybrid_alpha=0.5,
            fusion_method="rrf",
            rrf_k=60,
            min_relevance_score=min_relevance_score,
            abstain_on_low_relevance=abstain,
            expand_parent_context=expand_parent,
            enable_query_rewrite=True,
            enable_multi_query=False,
            enable_hyde=False,
            multi_query_count=3,
        )
        retriever.embedder = MagicMock()
        retriever.embedder.embed_query.return_value = np.ones(4, dtype="float32")
        retriever.vector_store = MagicMock()
        retriever.vector_store.search.return_value = [
            (c, 0.9 - i * 0.1) for i, c in enumerate(chunks)
        ]
        retriever.bm25_index = MagicMock()
        retriever.bm25_index.search.return_value = [(c, 5.0 - i) for i, c in enumerate(chunks)]
        retriever.reranker = MagicMock()
        retriever.reranker.rerank.side_effect = lambda q, cands, top_k=5: list(
            zip(cands, rerank_scores)
        )[:top_k]
        retriever.query_processor = QueryProcessor()
        return retriever

    def test_metadata_filtering(self):
        c1 = Chunk("doc a text", "c1", "d1", 0, {"filename": "a.md", "file_type": "md"})
        c2 = Chunk("doc b text", "c2", "d2", 0, {"filename": "b.pdf", "file_type": "pdf"})
        ret = self._make_retriever([c1, c2], rerank_scores=[0.8, 0.7], min_relevance_score=0.0)

        res = ret.retrieve("query", filters={"filename": "b.pdf"})
        assert len(res) == 1
        assert res[0][0].chunk_id == "c2"

        res_list = ret.retrieve("query", filters={"file_type": ["md", "pdf"]})
        assert len(res_list) == 2

    def test_strict_relevance_abstention(self):
        c1 = Chunk("irrelevant", "c1", "d1", 0, {"filename": "a.md"})
        ret = self._make_retriever(
            [c1], rerank_scores=[-4.5], min_relevance_score=0.0, abstain=True
        )
        assert ret.retrieve("completely unrelated query") == []

    def test_parent_context_expansion_and_deduplication(self):
        c1 = Chunk(
            "child one",
            "c1",
            "d1",
            0,
            {"filename": "a.md", "parent_id": "d1_p0", "parent_text": "Full parent paragraph."},
        )
        c2 = Chunk(
            "child two",
            "c2",
            "d1",
            1,
            {"filename": "a.md", "parent_id": "d1_p0", "parent_text": "Full parent paragraph."},
        )
        ret = self._make_retriever([c1, c2], rerank_scores=[0.95, 0.85], expand_parent=True)
        res = ret.retrieve("query")
        assert len(res) == 1
        assert res[0][0].text == "Full parent paragraph."
