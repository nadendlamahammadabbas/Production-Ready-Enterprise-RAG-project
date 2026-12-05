"""
Top-level orchestrator. This is the single entry point the API layer
(and tests, and batch scripts) call into — it wires ingestion, indexing,
retrieval, caching, and generation together.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from src.cache.redis_cache import QueryCache
from src.config import get_settings
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.generation.generator_factory import get_generator
from src.generation.verifier import FaithfulnessVerifier
from src.guardrails.engine import GuardrailEngine
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.document_loader import Document, DocumentLoader
from src.monitoring.logger import get_logger
from src.monitoring.metrics import (
    CHUNKS_INDEXED,
    DOCUMENTS_INGESTED,
    INGESTION_ERRORS,
    QUERY_COUNT,
    QUERY_LATENCY,
)
from src.retrieval.retriever import HybridRetriever
from src.utils.exceptions import RAGBaseException
from src.vectorstore.base import BaseVectorStore
from src.vectorstore.bm25_index import BM25Index
from src.vectorstore.factory import get_vector_store

logger = get_logger(__name__)


class RAGPipeline:
    def __init__(self, namespace: str = "default"):
        self.namespace = namespace
        self.settings = get_settings()

        self.loader = DocumentLoader()
        self.chunker = RecursiveChunker()
        self.embedder = SentenceTransformerEmbedder.get_singleton()
        self.vector_store: BaseVectorStore = get_vector_store(namespace=namespace)
        self.bm25_index = BM25Index(namespace=namespace)
        self.retriever = HybridRetriever(
            namespace=namespace,
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
        )
        self.generator = get_generator()
        self.cache = QueryCache()
        self.guardrails = GuardrailEngine()
        self.verifier = FaithfulnessVerifier()

    # ---------------- Ingestion ----------------

    def ingest_file(self, path: str | Path, original_filename: str | None = None) -> dict:
        try:
            document = self.loader.load(path, namespace=self.namespace)
            if original_filename:
                document.metadata["filename"] = original_filename
            return self._ingest_documents([document])
        except RAGBaseException as e:
            INGESTION_ERRORS.labels(reason=type(e).__name__).inc()
            logger.error("ingestion_failed", path=str(path), error=str(e))
            raise

    def ingest_text(self, title: str, content: str, metadata: dict | None = None) -> dict:
        """Ingest raw text directly (used by Watson Orchestrate & API skills)."""
        meta = {"filename": title, "file_type": "text", "namespace": self.namespace}
        if metadata:
            meta.update(metadata)
        document = Document(content=content, metadata=meta)
        return self._ingest_documents([document])

    def ingest_directory(self, dir_path: str | Path) -> dict:
        documents = self.loader.load_directory(dir_path, namespace=self.namespace)
        return self._ingest_documents(documents)

    def _ingest_documents(self, documents: list[Document]) -> dict:
        if not documents:
            return {"documents_ingested": 0, "chunks_indexed": 0, "skipped_duplicates": 0}

        new_docs: list[Document] = []
        skipped_duplicates = 0
        seen_hashes: set[str] = set()

        for doc in documents:
            if doc.doc_id in seen_hashes or self.vector_store.has_document(doc.doc_id):
                skipped_duplicates += 1
                logger.info(
                    "skipping_duplicate_document",
                    doc_id=doc.doc_id,
                    filename=doc.metadata.get("filename"),
                )
                continue
            seen_hashes.add(doc.doc_id)

            # Incremental re-indexing: remove stale versions of the same filename
            filename = doc.metadata.get("filename")
            if filename:
                for old_id in self.vector_store.find_doc_ids_by_filename(filename):
                    if old_id != doc.doc_id:
                        self.vector_store.delete_document(old_id)

            new_docs.append(doc)

        if not new_docs:
            return {
                "documents_ingested": 0,
                "chunks_indexed": 0,
                "skipped_duplicates": skipped_duplicates,
            }

        chunks = self.chunker.chunk_documents(new_docs)
        if not chunks:
            logger.warning("no_chunks_produced", num_documents=len(new_docs))
            return {
                "documents_ingested": len(new_docs),
                "chunks_indexed": 0,
                "skipped_duplicates": skipped_duplicates,
            }

        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_texts(texts)

        self.vector_store.add(chunks, embeddings)
        self.vector_store.save()

        # BM25 has no incremental add — rebuild from the full current corpus
        all_chunks = self.vector_store.all_chunks()
        self.bm25_index.rebuild(all_chunks)
        self.bm25_index.save()

        # Re-ingestion invalidates cached answers that may now be stale
        self.cache.invalidate_namespace(self.namespace)

        DOCUMENTS_INGESTED.labels(namespace=self.namespace).inc(len(new_docs))
        CHUNKS_INDEXED.labels(namespace=self.namespace).inc(len(chunks))

        logger.info(
            "ingestion_complete",
            namespace=self.namespace,
            documents=len(new_docs),
            chunks=len(chunks),
            skipped_duplicates=skipped_duplicates,
        )
        return {
            "documents_ingested": len(new_docs),
            "chunks_indexed": len(chunks),
            "skipped_duplicates": skipped_duplicates,
        }

    def delete_document(self, doc_id: str) -> dict:
        removed = self.vector_store.delete_document(doc_id)
        self.vector_store.save()
        self.bm25_index.rebuild(self.vector_store.all_chunks())
        self.bm25_index.save()
        self.cache.invalidate_namespace(self.namespace)
        return {"chunks_removed": removed}

    # ---------------- Query ----------------

    def query(
        self,
        question: str,
        top_k: int | None = None,
        use_cache: bool = True,
        chat_history: list[dict[str, str]] | None = None,
        filters: dict[str, Any] | None = None,
        enable_multi_query: bool | None = None,
        enable_hyde: bool | None = None,
    ) -> dict:
        start = time.perf_counter()
        status = "success"
        effective_cache = use_cache and not chat_history and not filters
        try:
            clean_question = question
            if self.settings.enable_guardrails:
                in_check = self.guardrails.check_input(question)
                if not in_check.allowed:
                    return {
                        "answer": (
                            "Request blocked by security guardrails "
                            f"({', '.join(in_check.violations)})."
                        ),
                        "sources": [],
                        "citations": [],
                        "confidence": 0.0,
                        "used_chunks": [],
                        "verification_badge": "Not enough evidence",
                        "faithfulness_score": 0.0,
                        "unsupported_claims": [],
                        "guardrail_blocked": True,
                        "usage": {},
                        "cached": False,
                    }
                clean_question = in_check.sanitized_text

            if effective_cache:
                cached = self.cache.get(self.namespace, clean_question)
                if cached is not None:
                    cached["cached"] = True
                    return cached

            ranked_chunks = self.retriever.retrieve(
                clean_question,
                top_k=top_k,
                chat_history=chat_history,
                filters=filters,
                enable_multi_query=enable_multi_query,
                enable_hyde=enable_hyde,
            )

            if not ranked_chunks:
                response = {
                    "answer": (
                        "I couldn't find enough reliable evidence in the knowledge base "
                        "to answer this question. Could you clarify or upload relevant documents?"
                    ),
                    "sources": [],
                    "citations": [],
                    "confidence": 0.0,
                    "used_chunks": [],
                    "verification_badge": "Not enough evidence",
                    "faithfulness_score": 0.0,
                    "unsupported_claims": [],
                    "guardrail_blocked": False,
                    "usage": {},
                    "cached": False,
                }
                return response

            if self.settings.enable_guardrails:
                ranked_chunks = self.guardrails.sanitize_chunks(ranked_chunks)

            response = self.generator.generate(clean_question, ranked_chunks)
            response["cached"] = False
            response["guardrail_blocked"] = False

            answer_str = str(response.get("answer", ""))
            if self.settings.enable_guardrails:
                out_check = self.guardrails.check_output(answer_str)
                answer_str = out_check.sanitized_text

            if self.settings.enable_faithfulness_verifier:
                v_res = self.verifier.verify(answer_str, ranked_chunks)
                response["answer"] = v_res.verified_answer
                response["verification_badge"] = v_res.badge
                response["faithfulness_score"] = v_res.faithfulness_score
                response["unsupported_claims"] = v_res.unsupported_claims
            else:
                response["answer"] = answer_str
                response.setdefault("verification_badge", "Verified")
                response.setdefault("faithfulness_score", 1.0)
                response.setdefault("unsupported_claims", [])

            if effective_cache:
                self.cache.set(self.namespace, clean_question, response)

            return response

        except RAGBaseException as e:
            status = "error"
            logger.error("query_failed", question=question, error=str(e))
            raise
        finally:
            QUERY_COUNT.labels(namespace=self.namespace, status=status).inc()
            QUERY_LATENCY.labels(namespace=self.namespace).observe(time.perf_counter() - start)
