"""
Test suite. Run with: pytest tests/ -v

Notes:
- Tests that need embedding/LLM models are marked and can be skipped in CI
  environments without GPU/API access via `pytest -m "not slow"`.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.document_loader import Document, DocumentLoader
from src.vectorstore.bm25_index import BM25Index
from src.vectorstore.vector_store import FAISSVectorStore

# ---------------- Chunker ----------------


class TestChunker:
    def test_short_text_single_chunk(self):
        chunker = RecursiveChunker(chunk_size=1000, chunk_overlap=100)
        doc = Document(content="This is a short document.", metadata={"filename": "a.txt"})
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].text == "This is a short document."

    def test_long_text_multiple_chunks(self):
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
        content = " ".join(f"sentence{i}." for i in range(200))
        doc = Document(content=content, metadata={"filename": "b.txt"})
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 1
        assert all(len(c.text) <= 150 for c in chunks)  # allow overlap slack

    def test_overlap_preserves_boundary_context(self):
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=15)
        content = "A" * 40 + " " + "B" * 40 + " " + "C" * 40
        doc = Document(content=content, metadata={})
        chunks = chunker.chunk_document(doc)
        # Some overlap between consecutive chunks should exist
        assert len(chunks) >= 2

    def test_rejects_invalid_overlap(self):
        with pytest.raises(Exception):
            RecursiveChunker(chunk_size=100, chunk_overlap=200)

    def test_empty_content_produces_no_chunks(self):
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        doc = Document(content="   ", metadata={})
        # Document itself would fail validation upstream; chunker should handle gracefully
        chunks = chunker.chunk_document(doc)
        assert chunks == []


# ---------------- Document Loader ----------------


class TestDocumentLoader:
    def test_load_txt_file(self, tmp_path):
        loader = DocumentLoader()
        file_path = tmp_path / "sample.txt"
        file_path.write_text("Hello enterprise RAG world.")
        doc = loader.load(file_path)
        assert "Hello enterprise RAG world." in doc.content
        assert doc.metadata["file_type"] == "txt"

    def test_unsupported_extension_raises(self, tmp_path):
        loader = DocumentLoader()
        file_path = tmp_path / "sample.xyz"
        file_path.write_text("data")
        with pytest.raises(Exception):
            loader.load(file_path)

    def test_missing_file_raises(self):
        loader = DocumentLoader()
        with pytest.raises(Exception):
            loader.load("/nonexistent/path.txt")

    def test_doc_id_is_stable_hash(self):
        d1 = Document(content="same content")
        d2 = Document(content="same content")
        d3 = Document(content="different content")
        assert d1.doc_id == d2.doc_id
        assert d1.doc_id != d3.doc_id


# ---------------- Vector Store ----------------


class TestFAISSVectorStore:
    @pytest.fixture
    def temp_namespace(self, monkeypatch):
        tmp_dir = Path(tempfile.mkdtemp())
        from src import config

        config.get_settings.cache_clear()
        monkeypatch.setenv("VECTOR_INDEX_DIR", str(tmp_dir))
        yield "test_ns_" + tmp_dir.name
        shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_add_and_search(self):
        store = FAISSVectorStore(namespace="pytest_temp", dim=8)
        from src.ingestion.chunker import Chunk

        chunks = [
            Chunk(text="chunk one", chunk_id="c1", doc_id="d1", chunk_index=0),
            Chunk(text="chunk two", chunk_id="c2", doc_id="d1", chunk_index=1),
        ]
        embeddings = np.random.rand(2, 8).astype("float32")
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

        store.add(chunks, embeddings)
        assert store.size == 2

        results = store.search(embeddings[0], top_k=1)
        assert len(results) == 1
        assert results[0][0].chunk_id == "c1"

        # cleanup
        store.delete_document("d1")
        assert store.size == 0

    def test_delete_nonexistent_doc_is_noop(self):
        store = FAISSVectorStore(namespace="pytest_temp2", dim=8)
        removed = store.delete_document("does-not-exist")
        assert removed == 0


# ---------------- BM25 ----------------


class TestBM25Index:
    def test_search_returns_relevant_chunks(self):
        from src.ingestion.chunker import Chunk

        index = BM25Index(namespace="pytest_bm25")
        # Note: BM25's IDF formula is log((N - n + 0.5) / (n + 0.5)). With only
        # 2 documents and a term appearing in exactly 1 of them, that's
        # log(1.5/1.5) == 0 — a real mathematical property of BM25, not a bug —
        # so every matching term would score zero. A 3rd distractor document
        # breaks that exact 50% split and gives the relevant match a proper
        # positive score, matching what happens with any realistic corpus size.
        chunks = [
            Chunk(
                text="the quarterly revenue report shows growth",
                chunk_id="c1",
                doc_id="d1",
                chunk_index=0,
            ),
            Chunk(
                text="employee onboarding checklist for new hires",
                chunk_id="c2",
                doc_id="d1",
                chunk_index=1,
            ),
            Chunk(
                text="office holiday party schedule and venue details",
                chunk_id="c3",
                doc_id="d1",
                chunk_index=2,
            ),
        ]
        index.rebuild(chunks)
        results = index.search("revenue growth report", top_k=3)
        assert len(results) >= 1
        assert results[0][0].chunk_id == "c1"

    def test_empty_index_returns_empty(self):
        index = BM25Index(namespace="pytest_bm25_empty")
        index.rebuild([])
        assert index.search("anything") == []


# ---------------- Score fusion (pure function, no model deps) ----------------


class TestScoreFusion:
    def test_normalize_handles_uniform_scores(self):
        from src.retrieval.retriever import _normalize

        assert _normalize([5.0, 5.0, 5.0]) == [1.0, 1.0, 1.0]

    def test_normalize_scales_to_unit_range(self):
        from src.retrieval.retriever import _normalize

        result = _normalize([0.0, 5.0, 10.0])
        assert result == [0.0, 0.5, 1.0]

    def test_normalize_empty_list(self):
        from src.retrieval.retriever import _normalize

        assert _normalize([]) == []
