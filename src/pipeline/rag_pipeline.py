"""
Top-level orchestrator. This is the single entry point the API layer
(and tests, and batch scripts) call into — it wires ingestion, indexing,
retrieval, caching, and generation together.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from src.cache.redis_cache import QueryCache
from src.cache.semantic_cache import SemanticCache
from src.config import get_settings
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.generation.adaptive import AdaptiveAnswerPlanner, AnswerStyle
from src.generation.generator_factory import get_generator
from src.generation.token_budget import TokenBudgetManager
from src.generation.verifier import FaithfulnessVerifier
from src.guardrails.engine import GuardrailEngine
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.document_loader import Document, DocumentLoader
from src.ingestion.extractors import extract_structured_document
from src.ingestion.review_queue import HumanReviewQueue
from src.ingestion.table_store import (
    TableStore,
    extract_tables_from_document,
    tables_to_index_chunks,
)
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

_GREETING_RE = re.compile(
    r"^(hi|hello|hey|good\s+(morning|afternoon|evening)|greetings|thanks|thank\s+you|help|what\s+can\s+you\s+do)[!?.]*$",
    re.IGNORECASE,
)


class RAGPipeline:
    def __init__(self, namespace: str = "default"):
        self.namespace = namespace
        self.settings = get_settings()

        self.loader = DocumentLoader()
        self.chunker = RecursiveChunker()
        self.embedder = SentenceTransformerEmbedder.get_singleton()
        self.vector_store: BaseVectorStore = get_vector_store(namespace=namespace)
        self.bm25_index = BM25Index(namespace=namespace)
        self.table_store = TableStore(namespace=namespace)
        self.review_queue = HumanReviewQueue(namespace=namespace)
        self.retriever = HybridRetriever(
            namespace=namespace,
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
        )
        self.generator = get_generator()
        self.cache = QueryCache()
        self.semantic_cache = SemanticCache()
        self.guardrails = GuardrailEngine()
        self.verifier = FaithfulnessVerifier()
        self.adaptive_planner = AdaptiveAnswerPlanner(
            default_style=self.settings.default_answer_style  # type: ignore[arg-type]
        )
        self.budget_manager = TokenBudgetManager()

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
        table_count = 0
        review_queued = 0
        for doc in new_docs:
            tables = extract_tables_from_document(doc)
            if tables:
                self.table_store.add_tables(tables)
                chunks.extend(tables_to_index_chunks(tables, doc.metadata))
                table_count += len(tables)
            extracted = extract_structured_document(doc)
            if extracted["low_confidence_fields"]:
                self.review_queue.enqueue(
                    doc_id=doc.doc_id,
                    filename=str(doc.metadata.get("filename", "unknown")),
                    doc_type=extracted["doc_type"],
                    low_confidence_fields=extracted["low_confidence_fields"],
                    extracted_fields=extracted["fields"],
                    min_confidence=extracted["min_confidence"],
                )
                review_queued += 1
        if table_count:
            self.table_store.save()

        if not chunks:
            logger.warning("no_chunks_produced", num_documents=len(new_docs))
            return {
                "documents_ingested": len(new_docs),
                "chunks_indexed": 0,
                "skipped_duplicates": skipped_duplicates,
                "tables_extracted": table_count,
                "review_queued": review_queued,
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
        self.semantic_cache.invalidate_namespace(self.namespace)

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
            "tables_extracted": table_count,
            "review_queued": review_queued,
        }

    def delete_document(self, doc_id: str) -> dict:
        removed = self.vector_store.delete_document(doc_id)
        self.vector_store.save()
        if self.table_store.delete_by_doc_id(doc_id):
            self.table_store.save()
        self.bm25_index.rebuild(self.vector_store.all_chunks())
        self.bm25_index.save()
        self.cache.invalidate_namespace(self.namespace)
        self.semantic_cache.invalidate_namespace(self.namespace)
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
        session_id: str | None = None,
        answer_style: AnswerStyle | None = None,
    ) -> dict:
        start = time.perf_counter()
        status = "success"
        plan = self.adaptive_planner.plan(
            question, session_id=session_id, requested_style=answer_style
        )
        effective_cache = use_cache and not chat_history and not filters and not answer_style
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
                        "intent": plan.intent,
                        "style": plan.style,
                        "cache_type": "none",
                        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                        "token_stats": {},
                        "usage": {},
                        "cached": False,
                    }
                clean_question = in_check.sanitized_text

            if _GREETING_RE.match(clean_question.strip()):
                doc_names = sorted(
                    {
                        str(c.metadata.get("filename", "unknown"))
                        for c in self.vector_store.all_chunks()
                    }
                )
                if doc_names:
                    docs_list = ", ".join(f"`{d}`" for d in doc_names[:8])
                    greeting_reply = (
                        "Hello! I'm your Enterprise RAG assistant. I can answer grounded "
                        f"questions across {len(doc_names)} indexed document(s): {docs_list}. "
                        "Ask me anything about your policies, security, IBM Cloud, or architecture!"
                    )
                else:
                    greeting_reply = (
                        "Hello! I'm your Enterprise RAG assistant. Upload a document using "
                        "the attach button or sidebar, and I'll answer questions grounded in it."
                    )
                return {
                    "answer": greeting_reply,
                    "sources": [],
                    "citations": [],
                    "confidence": 1.0,
                    "used_chunks": [],
                    "verification_badge": "Verified",
                    "faithfulness_score": 1.0,
                    "unsupported_claims": [],
                    "guardrail_blocked": False,
                    "intent": "quick_fact",
                    "style": plan.style,
                    "cache_type": "none",
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                    "token_stats": {},
                    "usage": {},
                    "cached": False,
                }

            if effective_cache:
                cached = self.cache.get(self.namespace, clean_question)
                if cached is not None:
                    cached["cached"] = True
                    cached["cache_type"] = "exact"
                    cached["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
                    return cached

            query_emb = None
            if effective_cache and self.semantic_cache.enabled:
                query_emb = self.embedder.embed_query(clean_question)
                sem_cached = self.semantic_cache.get(self.namespace, query_emb)
                if sem_cached is not None:
                    sem_cached["cached"] = True
                    sem_cached["cache_type"] = "semantic"
                    sem_cached["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
                    return sem_cached

            rolling_summary, recent_history = self.budget_manager.compress_history(chat_history)
            ranked_chunks = self.retriever.retrieve(
                clean_question,
                top_k=top_k,
                chat_history=recent_history or None,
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
                    "intent": plan.intent,
                    "style": plan.style,
                    "cache_type": "none",
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                    "token_stats": {},
                    "usage": {},
                    "cached": False,
                }
                return response

            if self.settings.enable_guardrails:
                ranked_chunks = self.guardrails.sanitize_chunks(ranked_chunks)

            packed_chunks, budget_stats = self.budget_manager.pack_context(ranked_chunks)

            gen_query = f"{clean_question}\n[Format guidance: {plan.instruction}]"
            if rolling_summary:
                gen_query = f"[Prior conversation summary: {rolling_summary}]\n{gen_query}"

            response = self.generator.generate(gen_query, packed_chunks)
            response["cached"] = False
            response["cache_type"] = "none"
            response["guardrail_blocked"] = False
            response["intent"] = plan.intent
            response["style"] = plan.style
            response["token_stats"] = {
                "context_tokens_before": budget_stats.tokens_before,
                "context_tokens_after": budget_stats.tokens_after,
                "tokens_saved": budget_stats.tokens_saved,
                "chunks_kept": budget_stats.chunks_kept,
                "chunks_dropped": budget_stats.chunks_dropped,
            }

            answer_str = str(response.get("answer", ""))
            if self.settings.enable_guardrails:
                out_check = self.guardrails.check_output(answer_str)
                answer_str = out_check.sanitized_text

            if self.settings.enable_faithfulness_verifier:
                v_res = self.verifier.verify(answer_str, packed_chunks)
                response["answer"] = v_res.verified_answer
                response["verification_badge"] = v_res.badge
                response["faithfulness_score"] = v_res.faithfulness_score
                response["unsupported_claims"] = v_res.unsupported_claims
            else:
                response["answer"] = answer_str
                response.setdefault("verification_badge", "Verified")
                response.setdefault("faithfulness_score", 1.0)
                response.setdefault("unsupported_claims", [])

            response["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)

            if effective_cache:
                self.cache.set(self.namespace, clean_question, response)
                if query_emb is not None:
                    self.semantic_cache.set(self.namespace, query_emb, response)

            return response

        except RAGBaseException as e:
            status = "error"
            logger.error("query_failed", question=question, error=str(e))
            raise
        finally:
            QUERY_COUNT.labels(namespace=self.namespace, status=status).inc()
            QUERY_LATENCY.labels(namespace=self.namespace).observe(time.perf_counter() - start)
