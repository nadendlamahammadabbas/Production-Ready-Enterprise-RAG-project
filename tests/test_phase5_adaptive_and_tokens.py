"""
Phase 5 tests: AdaptiveAnswerPlanner, TokenBudgetManager, SemanticCache,
and end-to-end token/adaptive pipeline wiring.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
from src.cache.semantic_cache import SemanticCache
from src.generation.adaptive import AdaptiveAnswerPlanner
from src.generation.token_budget import TokenBudgetManager
from src.ingestion.chunker import Chunk
from src.pipeline.rag_pipeline import RAGPipeline


class TestAdaptiveAnswerPlanner:
    def test_detects_intents_and_remembers_session_style(self):
        planner = AdaptiveAnswerPlanner(default_style="auto")

        p1 = planner.plan("Compare FAISS versus Qdrant", session_id="s1", requested_style="concise")
        assert p1.intent == "comparison"
        assert p1.style == "concise"
        assert "Markdown comparison table" in p1.instruction
        assert "ultra-concise" in p1.instruction

        # Subsequent call on same session remembers "concise"
        p2 = planner.plan("How to configure Redis?", session_id="s1")
        assert p2.intent == "steps"
        assert p2.style == "concise"

        assert planner.detect_intent("Summarize the Q3 report") == "summary"
        assert planner.detect_intent("Show a table of plans") == "table"
        assert planner.detect_intent("Explain how RRF works") == "explanation"
        assert planner.detect_intent("What is the port number?") == "quick_fact"


class TestTokenBudgetManager:
    def test_dedupes_overlapping_chunks_and_packs_to_budget(self):
        mgr = TokenBudgetManager(max_context_tokens=80, recent_turns=2)
        c1 = Chunk("Enterprise RAG supports hybrid vector and BM25 search.", "c1", "d1", 0, {})
        c1_dup = Chunk("Enterprise RAG supports hybrid vector and BM25 search.", "c2", "d1", 1, {})
        c3 = Chunk("Word " * 200, "c3", "d1", 2, {})

        selected, stats = mgr.pack_context([(c1, 0.9), (c1_dup, 0.85), (c3, 0.7)])
        assert stats.chunks_dropped >= 1
        assert stats.tokens_after <= 85
        assert stats.tokens_saved > 0
        assert len(selected) >= 1

    def test_rolling_chat_history_compression(self):
        mgr = TokenBudgetManager(recent_turns=2)
        history = [
            {"role": "user", "content": "Tell me about IBM IAM"},
            {"role": "assistant", "content": "IBM IAM handles OAuth2 tokens."},
            {"role": "user", "content": "How about Watson Orchestrate?"},
            {"role": "assistant", "content": "It runs enterprise skills."},
        ]
        summary, recent = mgr.compress_history(history)
        assert len(recent) == 2
        assert "IBM IAM" in summary


class TestSemanticCache:
    def test_semantic_hit_miss_and_invalidation(self):
        cache = SemanticCache(threshold=0.90, ttl_seconds=60)
        v1 = np.array([1.0, 0.0, 0.0], dtype="float32")
        v_similar = np.array([0.99, 0.1, 0.0], dtype="float32")
        v_diff = np.array([0.0, 1.0, 0.0], dtype="float32")

        cache.set("ns1", v1, {"answer": "Cached semantic answer"})
        hit = cache.get("ns1", v_similar)
        assert hit is not None
        assert hit["answer"] == "Cached semantic answer"

        assert cache.get("ns1", v_diff) is None

        cache.invalidate_namespace("ns1")
        assert cache.get("ns1", v_similar) is None


class TestPhase5PipelineIntegration:
    def test_semantic_cache_hit_and_token_stats(self, tmp_path, monkeypatch):
        from src import config

        config.get_settings.cache_clear()
        monkeypatch.setenv("VECTOR_INDEX_DIR", str(tmp_path / "idx"))
        monkeypatch.setenv("ENABLE_CACHE", "false")  # disable Redis so semantic cache is exercised
        monkeypatch.setenv("ENABLE_SEMANTIC_CACHE", "true")
        monkeypatch.setenv("USE_RERANKER", "false")

        fake_embedder = MagicMock()
        fake_embedder.embed_texts.side_effect = lambda texts: np.ones(
            (len(texts), 768), dtype="float32"
        )
        fake_embedder.embed_query.return_value = np.ones(768, dtype="float32")

        fake_generator = MagicMock()
        fake_generator.generate.return_value = {
            "answer": "Enterprise RAG uses hybrid search [Source 1].",
            "sources": [
                {
                    "index": 1,
                    "filename": "doc.txt",
                    "doc_id": "d1",
                    "chunk_id": "c1",
                    "relevance_score": 0.9,
                    "text_preview": "...",
                }
            ],
            "citations": ["doc.txt"],
            "confidence": 0.9,
            "used_chunks": [1],
            "usage": {"input_tokens": 20, "output_tokens": 10},
        }

        with (
            patch(
                "src.pipeline.rag_pipeline.SentenceTransformerEmbedder.get_singleton",
                return_value=fake_embedder,
            ),
            patch(
                "src.retrieval.retriever.SentenceTransformerEmbedder.get_singleton",
                return_value=fake_embedder,
            ),
            patch("src.pipeline.rag_pipeline.get_generator", return_value=fake_generator),
        ):
            pipeline = RAGPipeline(namespace="p5_ns")
            pipeline.ingest_text(
                "doc.txt", "Enterprise RAG uses hybrid search with FAISS and BM25."
            )

            r1 = pipeline.query("Explain how Enterprise RAG searches?", session_id="u1")
            assert r1["cache_type"] == "none"
            assert r1["intent"] == "explanation"
            assert r1["token_stats"]["chunks_kept"] >= 1
            assert r1["latency_ms"] >= 0.0

            # Second query hits semantic cache without calling generator again
            r2 = pipeline.query("How does Enterprise RAG search?", session_id="u1")
            assert r2["cached"] is True
            assert r2["cache_type"] == "semantic"
            assert fake_generator.generate.call_count == 1

        config.get_settings.cache_clear()
