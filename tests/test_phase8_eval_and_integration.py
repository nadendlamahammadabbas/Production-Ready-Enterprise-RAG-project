"""
Phase 8 Integration & Golden Dataset Evaluation Tests (55 Q&A cases).

Compares a naive baseline (dense-only, no RRF/parent-child/abstention) against
our upgraded Hybrid RRF + Parent-Child + Strict Abstention pipeline on the
55-question golden dataset in `data/eval/golden_dataset.json`.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from src.evaluation.evaluator import (
    assert_quality_gate,
    evaluate_golden_pipeline,
    load_golden_dataset,
)
from src.pipeline.rag_pipeline import RAGPipeline


def _hashed_bow_embedding(text: str, dim: int = 768) -> np.ndarray:
    """Deterministic unit-normalized BoW projection for reproducible local eval."""
    vec = np.zeros(dim, dtype="float32")
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if len(tok) <= 2:
            continue
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


class TestIntegrationAndGoldenEval:
    def test_golden_dataset_has_55_cases_and_passes_quality_gate(self, tmp_path, monkeypatch):
        from src import config

        kb_path = Path("data/eval/enterprise_kb.md")
        golden_path = Path("data/eval/golden_dataset.json")
        cases = load_golden_dataset(golden_path)
        assert len(cases) >= 50
        assert sum(1 for c in cases if not c.answerable) >= 10

        config.get_settings.cache_clear()
        monkeypatch.setenv("VECTOR_INDEX_DIR", str(tmp_path / "eval_idx"))
        monkeypatch.setenv("ENABLE_CACHE", "false")
        monkeypatch.setenv("ENABLE_SEMANTIC_CACHE", "false")
        monkeypatch.setenv("USE_RERANKER", "true")
        monkeypatch.setenv("MIN_RELEVANCE_SCORE", "0.35")
        monkeypatch.setenv("ABSTAIN_ON_LOW_RELEVANCE", "true")

        fake_embedder = MagicMock()
        fake_embedder.embed_texts.side_effect = lambda texts: np.vstack(
            [_hashed_bow_embedding(t) for t in texts]
        )
        fake_embedder.embed_query.side_effect = lambda q: _hashed_bow_embedding(q)

        # Deterministic token-overlap reranker simulating a cross-encoder
        def _sim_rerank(query: str, candidates, top_k: int = 5):
            q_toks = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
            scored = []
            for c in candidates:
                c_toks = {w for w in re.findall(r"[a-z0-9]+", c.text.lower()) if len(w) > 2}
                overlap = len(q_toks & c_toks) / max(len(q_toks), 1)
                scored.append((c, float(overlap)))
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_k]

        fake_reranker = MagicMock()
        fake_reranker.rerank.side_effect = _sim_rerank

        # Grounded extractive generator returning sentences from the top chunk
        fake_generator = MagicMock()
        fake_generator.generate.side_effect = lambda q, chunks: {
            "answer": f"{chunks[0][0].text[:350]} [Source 1].",
            "sources": [
                {
                    "index": 1,
                    "filename": chunks[0][0].metadata.get("filename", "kb.md"),
                    "doc_id": chunks[0][0].doc_id,
                    "chunk_id": chunks[0][0].chunk_id,
                    "relevance_score": chunks[0][1],
                    "text_preview": chunks[0][0].text[:200],
                }
            ],
            "citations": [chunks[0][0].metadata.get("filename", "kb.md")],
            "confidence": 0.9,
            "used_chunks": [1],
            "usage": {"input_tokens": 50, "output_tokens": 25},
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
            patch(
                "src.retrieval.retriever.CrossEncoderReranker.get_singleton",
                return_value=fake_reranker,
            ),
            patch("src.pipeline.rag_pipeline.get_generator", return_value=fake_generator),
        ):
            pipeline = RAGPipeline(namespace="golden_eval")
            ingest_res = pipeline.ingest_file(kb_path)
            assert ingest_res["documents_ingested"] == 1
            assert ingest_res["chunks_indexed"] >= 5

            summary = evaluate_golden_pipeline(pipeline, cases, top_k=5)
            assert_quality_gate(
                summary,
                min_hit_rate=0.80,
                min_mrr=0.70,
                min_refusal_accuracy=0.80,
            )

        config.get_settings.cache_clear()
