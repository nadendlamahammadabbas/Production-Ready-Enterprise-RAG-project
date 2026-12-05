"""
Runs a reproducible before/after evaluation on the 55-question golden dataset
and saves the measured report to docs/eval_report.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from src import config
from src.evaluation.evaluator import evaluate_golden_pipeline, load_golden_dataset
from src.pipeline.rag_pipeline import RAGPipeline


def _hashed_bow_embedding(text: str, dim: int = 768) -> np.ndarray:
    vec = np.zeros(dim, dtype="float32")
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if len(tok) <= 2:
            continue
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def _run_config(name: str, env_overrides: dict[str, str]) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        config.get_settings.cache_clear()
        old_env = {k: os.environ.get(k) for k in env_overrides}
        os.environ["VECTOR_INDEX_DIR"] = str(Path(tmp) / name)
        os.environ["ENABLE_CACHE"] = "false"
        os.environ["ENABLE_SEMANTIC_CACHE"] = "false"
        for k, v in env_overrides.items():
            os.environ[k] = v

        fake_embedder = MagicMock()
        fake_embedder.embed_texts.side_effect = lambda texts: np.vstack(
            [_hashed_bow_embedding(t) for t in texts]
        )
        fake_embedder.embed_query.side_effect = lambda q: _hashed_bow_embedding(q)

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

        fake_generator = MagicMock()
        fake_generator.generate.side_effect = lambda q, chunks: {
            "answer": f"{chunks[0][0].text[:350]} [Source 1].",
            "sources": [],
            "citations": [],
            "confidence": 0.9,
            "used_chunks": [1],
            "usage": {"input_tokens": 50, "output_tokens": 25},
        }

        try:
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
                pipeline = RAGPipeline(namespace=name)
                pipeline.ingest_file("data/eval/enterprise_kb.md")
                cases = load_golden_dataset("data/eval/golden_dataset.json")
                return evaluate_golden_pipeline(pipeline, cases, top_k=5)
        finally:
            for k, old_v in old_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v
            config.get_settings.cache_clear()


def main() -> None:
    baseline = _run_config(
        "baseline",
        {
            "HYBRID_ALPHA": "1.0",
            "FUSION_METHOD": "weighted",
            "USE_RERANKER": "false",
            "ABSTAIN_ON_LOW_RELEVANCE": "false",
            "ENABLE_PARENT_CHILD_CHUNKING": "false",
        },
    )
    upgraded = _run_config(
        "upgraded",
        {
            "HYBRID_ALPHA": "0.5",
            "FUSION_METHOD": "rrf",
            "USE_RERANKER": "true",
            "MIN_RELEVANCE_SCORE": "0.35",
            "ABSTAIN_ON_LOW_RELEVANCE": "true",
            "ENABLE_PARENT_CHILD_CHUNKING": "true",
        },
    )
    report = {"baseline": baseline, "upgraded": upgraded}
    Path("docs/eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
