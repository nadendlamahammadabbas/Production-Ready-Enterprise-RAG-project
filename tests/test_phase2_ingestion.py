"""
Phase 2 tests: validation, OCR fallback, structure-aware + parent-child chunking,
JSON vector-store persistence, vector-store factory, content-hash dedupe, and
incremental re-indexing.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.document_loader import Document, DocumentLoader
from src.pipeline.rag_pipeline import RAGPipeline
from src.utils.exceptions import DocumentLoadError
from src.vectorstore.factory import get_vector_store
from src.vectorstore.vector_store import FAISSVectorStore


class TestDocumentLoaderValidationAndOCR:
    def test_rejects_empty_and_spoofed_files(self, tmp_path):
        loader = DocumentLoader()

        empty_txt = tmp_path / "empty.txt"
        empty_txt.write_bytes(b"")
        with pytest.raises(DocumentLoadError, match="empty"):
            loader.load(empty_txt)

        fake_pdf = tmp_path / "fake.pdf"
        fake_pdf.write_bytes(b"NOT_A_PDF_HEADER")
        with pytest.raises(DocumentLoadError, match="magic-byte"):
            loader.load(fake_pdf)

        fake_docx = tmp_path / "fake.docx"
        fake_docx.write_bytes(b"NOT_A_ZIP")
        with pytest.raises(DocumentLoadError, match="magic-byte"):
            loader.load(fake_docx)

        binary_txt = tmp_path / "bin.txt"
        binary_txt.write_bytes(b"hello\x00world")
        with pytest.raises(DocumentLoadError, match="binary"):
            loader.load(binary_txt)

    def test_ocr_fallback_for_scanned_pdf(self, tmp_path):
        pdf_path = tmp_path / "scanned.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\n%fake-pdf-body")

        fake_reader = MagicMock()
        fake_reader.pages = [SimpleNamespace(extract_text=lambda: "")]

        loader = DocumentLoader()
        with (
            patch("src.ingestion.document_loader.PdfReader", return_value=fake_reader),
            patch.object(
                DocumentLoader, "_ocr_pdf_page", return_value="Scanned invoice total $420."
            ),
        ):
            doc = loader.load(pdf_path, namespace="finance")

        assert doc.metadata["ocr_used"] is True
        assert doc.metadata["num_pages"] == 1
        assert "doc_hash" in doc.metadata
        assert "ingested_at" in doc.metadata
        assert "[Page 1]" in doc.content
        assert "Scanned invoice total $420." in doc.content


class TestStructureAwareAndParentChildChunking:
    def test_tracks_section_and_page_metadata(self):
        text = (
            "[Page 2]\n\n"
            "## Refund Policy\n\n"
            "Customers may request a full refund within 30 calendar days of purchase.\n\n"
            "| Tier | Window |\n"
            "| --- | --- |\n"
            "| Standard | 30 days |\n"
        )
        doc = Document(content=text, metadata={"filename": "handbook.md"})
        chunker = RecursiveChunker(
            chunk_size=120, chunk_overlap=20, parent_chunk_size=400, parent_child=True
        )
        chunks = chunker.chunk_document(doc)

        assert len(chunks) >= 1
        assert any(c.metadata.get("section") == "Refund Policy" for c in chunks)
        assert any(c.metadata.get("page") == 2 for c in chunks)
        assert all("parent_id" in c.metadata and "parent_text" in c.metadata for c in chunks)
        assert any("Standard | 30 days" in c.metadata["parent_text"] for c in chunks)


class TestVectorStoreJSONAndFactory:
    def test_json_persistence_roundtrip_and_lookup(self, tmp_path, monkeypatch):
        from src import config

        config.get_settings.cache_clear()
        monkeypatch.setenv("VECTOR_INDEX_DIR", str(tmp_path / "vec"))
        monkeypatch.setenv("EMBEDDING_DIM", "4")

        store = FAISSVectorStore(namespace="json_ns", dim=4)
        chunks = RecursiveChunker(
            chunk_size=200, chunk_overlap=20, parent_child=False
        ).chunk_document(
            Document(
                content="Enterprise RAG architecture guide.", metadata={"filename": "arch.txt"}
            )
        )
        emb = np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32")
        store.add(chunks, emb)
        store.save()

        assert (tmp_path / "vec" / "json_ns" / "metadata.json").exists()
        assert not (tmp_path / "vec" / "json_ns" / "metadata.pkl").exists()
        assert store.has_document(chunks[0].doc_id)
        assert store.find_doc_ids_by_filename("arch.txt") == [chunks[0].doc_id]

        # Reload from JSON
        reloaded = FAISSVectorStore(namespace="json_ns", dim=4)
        assert reloaded.size == 1
        assert reloaded.has_document(chunks[0].doc_id)

        config.get_settings.cache_clear()

    def test_vector_store_factory_rejects_unknown_backend(self, monkeypatch):
        from src import config

        config.get_settings.cache_clear()
        monkeypatch.setenv("VECTOR_STORE_BACKEND", "unknown_db")
        with pytest.raises(ValueError):
            get_vector_store("default")
        config.get_settings.cache_clear()


class TestDedupeAndIncrementalReindexing:
    def test_skips_duplicate_and_replaces_updated_filename(self, tmp_path, monkeypatch):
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

        with (
            patch(
                "src.pipeline.rag_pipeline.SentenceTransformerEmbedder.get_singleton",
                return_value=fake_embedder,
            ),
            patch(
                "src.retrieval.retriever.SentenceTransformerEmbedder.get_singleton",
                return_value=fake_embedder,
            ),
            patch("src.pipeline.rag_pipeline.get_generator", return_value=MagicMock()),
        ):
            pipeline = RAGPipeline(namespace="dedupe_ns")

            r1 = pipeline.ingest_text(
                "guide.txt", "Version 1 of the enterprise guide with enough text."
            )
            assert r1["documents_ingested"] == 1
            assert r1["skipped_duplicates"] == 0
            first_doc_ids = pipeline.vector_store.find_doc_ids_by_filename("guide.txt")
            assert len(first_doc_ids) == 1

            # Identical content -> skipped as duplicate
            r2 = pipeline.ingest_text(
                "guide.txt", "Version 1 of the enterprise guide with enough text."
            )
            assert r2["documents_ingested"] == 0
            assert r2["skipped_duplicates"] == 1

            # Updated content with same filename -> replaces old version cleanly
            r3 = pipeline.ingest_text(
                "guide.txt", "Version 2 of the enterprise guide with updated rules."
            )
            assert r3["documents_ingested"] == 1
            new_doc_ids = pipeline.vector_store.find_doc_ids_by_filename("guide.txt")
            assert len(new_doc_ids) == 1
            assert new_doc_ids != first_doc_ids

        config.get_settings.cache_clear()
