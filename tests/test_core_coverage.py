"""
Additional unit tests for core pipeline, cache, prompt templates, loader, and evaluator
to satisfy the >= 80% coverage gate.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from src.cache.redis_cache import QueryCache
from src.evaluation.evaluator import EvalCase, RAGEvaluator
from src.generation.generator_factory import get_generator
from src.generation.prompt_templates import build_context_block, build_user_message
from src.ingestion.chunker import Chunk
from src.ingestion.document_loader import DocumentLoader
from src.pipeline.rag_pipeline import RAGPipeline
from src.retrieval.retriever import HybridRetriever
from src.utils.exceptions import GenerationError


class TestQueryCache:
    def test_cache_get_set_invalidate_with_mock_redis(self):
        fake_redis = MagicMock()
        fake_redis.get.return_value = '{"answer": "cached!"}'
        fake_redis.scan_iter.return_value = ["rag:cache:ns:1"]

        with patch("src.cache.redis_cache.redis.from_url", return_value=fake_redis):
            cache = QueryCache()
            assert cache.get("ns", "Hello?") == {"answer": "cached!"}
            cache.set("ns", "Hello?", {"answer": "fresh"})
            fake_redis.setex.assert_called_once()
            cache.invalidate_namespace("ns")
            fake_redis.delete.assert_called_once_with("rag:cache:ns:1")

    def test_cache_fails_open_when_redis_down(self):
        with patch("src.cache.redis_cache.redis.from_url", side_effect=ConnectionError("down")):
            cache = QueryCache()
            assert cache.get("ns", "q") is None
            cache.set("ns", "q", {"a": 1})
            cache.invalidate_namespace("ns")


class TestPromptTemplatesAndFactory:
    def test_build_context_and_user_message(self):
        c = Chunk(
            chunk_id="c1",
            doc_id="d1",
            text="Refund within 30 days.",
            chunk_index=0,
            metadata={"filename": "policy.md"},
        )
        ctx = build_context_block([(c, 0.92)])
        assert "[Source 1]" in ctx
        assert "policy.md" in ctx
        msg = build_user_message("What is the refund window?", [(c, 0.92)])
        assert "Refund within 30 days." in msg
        assert "What is the refund window?" in msg

    def test_generator_factory_unknown_provider_raises(self, monkeypatch):
        from src import config

        config.get_settings.cache_clear()
        monkeypatch.setenv("LLM_PROVIDER", "unknown_provider")
        with pytest.raises(ValueError):
            get_generator()
        config.get_settings.cache_clear()


class TestDocumentLoaderFormats:
    def test_load_html_and_directory(self, tmp_path):
        html_file = tmp_path / "page.html"
        html_file.write_text(
            "<html><head><title>Doc</title></head><body><script>bad()</script><p>Hello HTML</p></body></html>"
        )
        md_file = tmp_path / "notes.md"
        md_file.write_text("# Heading\nSome markdown content.")

        loader = DocumentLoader()
        docs = loader.load_directory(tmp_path, namespace="test_ns")
        assert len(docs) == 2
        texts = " ".join(d.content for d in docs)
        assert "Hello HTML" in texts
        assert "bad()" not in texts
        assert "Some markdown content." in texts


class TestPipelineAndRetrieverMocked:
    def test_pipeline_ingest_query_delete_flow(self, tmp_path, monkeypatch):
        from src import config

        config.get_settings.cache_clear()
        monkeypatch.setenv("VECTOR_INDEX_DIR", str(tmp_path / "idx"))
        monkeypatch.setenv("ENABLE_CACHE", "false")
        monkeypatch.setenv("USE_RERANKER", "false")

        fake_embedder = MagicMock()
        fake_embedder.embed_texts.side_effect = lambda texts: np.ones(
            (len(texts), 768), dtype="float32"
        )
        fake_embedder.embed_query.return_value = np.ones(768, dtype="float32")

        fake_generator = MagicMock()
        fake_generator.generate.return_value = {
            "answer": "Policy says 30 days [Source 1].",
            "sources": [
                {
                    "index": 1,
                    "filename": "policy.txt",
                    "doc_id": "d1",
                    "chunk_id": "c1",
                    "relevance_score": 0.9,
                    "text_preview": "...",
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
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
            pipeline = RAGPipeline(namespace="unit_ns")
            res_ingest = pipeline.ingest_text("policy.txt", "Customers get a 30-day full refund.")
            assert res_ingest["documents_ingested"] == 1
            assert res_ingest["chunks_indexed"] >= 1

            res_greet = pipeline.query("hello")
            assert "Enterprise RAG assistant" in res_greet["answer"]
            assert res_greet["verification_badge"] == "Verified"

            res_query = pipeline.query("What is the refund policy?")
            assert "30 days" in res_query["answer"]
            assert res_query["cached"] is False

            # Empty query returns no chunks
            assert pipeline.retriever.retrieve("   ") == []

            # Delete document
            doc_id = pipeline.vector_store.all_chunks()[0].doc_id
            del_res = pipeline.delete_document(doc_id)
            assert del_res["chunks_removed"] >= 1

            # Query after deletion returns abstention message
            empty_res = pipeline.query("What is the refund policy?")
            assert "enough reliable evidence" in empty_res["answer"]

        config.get_settings.cache_clear()

    def test_retriever_weighted_fusion(self):
        c1 = Chunk(chunk_id="c1", doc_id="d1", text="alpha", chunk_index=0, metadata={})
        c2 = Chunk(chunk_id="c2", doc_id="d1", text="beta", chunk_index=1, metadata={})
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.settings = SimpleNamespace(hybrid_alpha=0.7, rrf_k=60, fusion_method="weighted")
        fused = retriever._fuse([(c1, 0.9), (c2, 0.2)], [(c2, 5.0)])
        assert len(fused) == 2


class TestEvaluatorMocked:
    def test_evaluate_suite_with_mock_pipeline_and_judge(self):
        fake_chunk = Chunk(
            chunk_id="c1",
            doc_id="doc1",
            text="Refunds are 30 days.",
            chunk_index=0,
            metadata={"filename": "a.txt"},
        )
        fake_pipeline = MagicMock()
        fake_pipeline.retriever.retrieve.return_value = [(fake_chunk, 0.9)]
        fake_pipeline.generator.generate.return_value = {"answer": "30 days."}

        fake_judge_resp = SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="text",
                    text='```json\n{"faithfulness": 1.0, "relevance": 0.9, "reasoning": "ok"}\n```',
                )
            ]
        )
        fake_anthropic = MagicMock()
        fake_anthropic.messages.create.return_value = fake_judge_resp

        with (
            patch("src.evaluation.evaluator.RAGPipeline", return_value=fake_pipeline),
            patch(
                "src.evaluation.evaluator.SentenceTransformerEmbedder.get_singleton",
                return_value=MagicMock(),
            ),
            patch("src.evaluation.evaluator.anthropic.Anthropic", return_value=fake_anthropic),
        ):
            ev = RAGEvaluator(namespace="default")
            summary = ev.evaluate_suite([EvalCase(question="Refund?", relevant_doc_ids=["doc1"])])
            assert summary["num_cases"] == 1
            assert summary["avg_faithfulness"] == 1.0
            assert summary["avg_retrieval_precision"] == 1.0

    def test_rag_exception_import_smoke(self):
        err = GenerationError("boom")
        assert "boom" in str(err)
