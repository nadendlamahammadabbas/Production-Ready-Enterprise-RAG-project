# Phase 0 — Repository Audit (`enterprise_rag`)

**Date:** 2026-12-04  
**Scope:** Full read-only inspection of `d:\Production-Ready Enterprise RAG project\enterprise_rag` (code, config, tests, Docker, dependencies, git state).

---

## 1. What Currently Exists

| Layer | Files | Current Implementation |
|---|---|---|
| **Config & Core** | `src/config.py`, `src/utils/exceptions.py`, `src/monitoring/logger.py`, `src/monitoring/metrics.py` | `pydantic-settings` `Settings` singleton; `structlog` JSON/console logging; Prometheus counters/histograms; custom `RAGBaseException` hierarchy. |
| **Ingestion** | `src/ingestion/document_loader.py`, `src/ingestion/chunker.py` | Loaders for `.pdf` (`pypdf`), `.docx` (`python-docx`), `.html`/`.htm` (`BeautifulSoup`), `.txt`/`.md`. `RecursiveChunker` (character-based splitting with overlap). SHA-256 `doc_id` content hash. |
| **Embeddings & Indexes** | `src/embeddings/embedder.py`, `src/vectorstore/vector_store.py`, `src/vectorstore/bm25_index.py` | `SentenceTransformerEmbedder` (`all-mpnet-base-v2`, 768d); `FAISSVectorStore` (`IndexIDMap2` over `IndexFlatIP`, pickled metadata); `BM25Index` (`BM25Okapi`, pickled). Namespace-scoped directories under `data/vector_index/`. |
| **Retrieval** | `src/retrieval/retriever.py`, `src/retrieval/reranker.py` | `HybridRetriever` with RRF (`rrf_k=60`) and weighted min-max fusion; `CrossEncoderReranker` (`ms-marco-MiniLM-L-6-v2`). |
| **Generation** | `src/generation/base_generator.py`, `llm_client.py`, `ollama_client.py`, `generator_factory.py`, `prompt_templates.py` | `ClaudeGenerator` (Anthropic) and `OllamaGenerator` (local). Static `SYSTEM_PROMPT` with basic grounding rules. |
| **IBM Integrations** | `src/ibm/iam_client.py`, `watson_orchestrate.py`, `ibm_bob.py` | `IBMIAMClient` + `IBMIAMTokenVerifier` (JWKS RS256); `WatsonOrchestrateClient` + OpenAPI 3.0.3 skill spec; `IBMBobClient` (Ask/Plan/Agent) + `BobSecurityScanner`. |
| **Cache** | `src/cache/redis_cache.py` | Exact-match Redis query cache keyed by `(namespace, lower(query))`; fails open if Redis is unreachable. |
| **API** | `src/api/main.py`, `ibm_router.py`, `schemas.py`, `security.py`, `dependencies.py` | FastAPI endpoints: `/health`, `/metrics`, `/query`, `/ingest/file`, `/documents/{doc_id}`, `/namespaces/{ns}/stats`, `/iam/whoami`, `/orchestrate/*`, `/bob/*`. |
| **Evaluation & Scripts** | `src/evaluation/evaluator.py`, `scripts/ingest_cli.py`, `scripts/run_eval.py` | Lightweight LLM-as-judge (`RAGEvaluator` using Anthropic directly) + retrieval precision. |
| **Tests** | `tests/test_pipeline.py`, `tests/test_ibm_integrations.py` | 29 unit/API tests passing (16 core + 13 IBM/RRF/API). |
| **Frontend & CI** | *None* | No frontend UI (`frontend/` missing); no `Makefile`; no `.github/workflows/` CI; no `ruff`/`black`/`mypy` config. |

---

## 2. Bugs, Hallucination Sources, Security Gaps, Performance & Missing Tests (Ranked by Severity)

### CRITICAL
1. **No Git Repository / Remote Configured:** `d:\Production-Ready Enterprise RAG project` is not initialized as a git repo (`.git` missing; `origin` not linked to `nadendlamahammadabbas/Production-Ready-Enterprise-RAG-project`).
2. **No Post-Generation Faithfulness / Hallucination Verification:** `ClaudeGenerator` and `OllamaGenerator` return raw LLM output directly to the user without verifying whether claims are actually supported by `ranked_chunks` (no NLI/claim-level check, no "Verified / Partially verified / Not enough evidence" badge).
3. **No Relevance Cutoff Abstention in `RAGPipeline.query`:** In `retriever.py`, if all reranked chunks are below `min_relevance_score`, line 72 falls back to `reranked[:1]` (`filtered if filtered else reranked[:1]`). That forces an irrelevant chunk into the LLM prompt instead of abstaining with `"not enough evidence"`.
4. **No Prompt-Injection Sanitization on Retrieved Documents or User Queries (OWASP LLM01):** `QueryRequest` only checks length (`1..2000`). Untrusted ingested PDFs/HTML/DOCX can embed indirect prompt injections (`Ignore previous instructions...`) that flow straight into `build_user_message()`. `BobSecurityScanner` only runs on `/bob/assist`, not `/query` or `/orchestrate/query`.

### HIGH
5. **No Frontend UI/UX:** There is no React/TypeScript/Vite chatbot interface at all — only raw HTTP endpoints.
6. **CORS Wildcard (`allow_origins=["*"]`):** `src/api/main.py` allows all origins with `allow_methods=["*"]` and `allow_headers=["*"]`.
7. **Pickle Deserialization Risk (`metadata.pkl`, `bm25.pkl`):** `FAISSVectorStore` and `BM25Index` use Python `pickle` for metadata persistence. Pickle is unsafe against tampered files and brittle across schema changes (JSON/SQLite/Qdrant is safer).
8. **No File Size / MIME Validation on `/ingest/file`:** `ingest_file` streams an unbounded `UploadFile` to disk without checking file size limits or magic bytes, risking DoS/disk exhaustion.
9. **No Scanned-PDF OCR Fallback:** `DocumentLoader._load_pdf` uses `pypdf` `extract_text()` only; scanned PDFs silently fail with `"produced empty content"`.
10. **No Parent-Child / Structure-Aware Chunking:** `RecursiveChunker` splits purely by character count (`800` chars) and collapses all whitespace (`re.sub(r"\s+", " ", text)`), destroying Markdown headings, tables, and code blocks.
11. **No Streaming (`/chat` SSE) & No Conversation Persistence:** `/query` is synchronous single-turn only; no SQLite/Postgres conversation history, no rolling summary, no follow-up query rewriting.
12. **Evaluator Coupled to Anthropic Only & No Golden Dataset:** `RAGEvaluator` hardcodes `anthropic.Anthropic(...)`, fails if `llm_provider == "ollama"` or no Anthropic key is set, has no golden dataset (`>= 50` Q&A pairs), and no RAGAS/DeepEval integration.

### MEDIUM
13. **In-Memory Rate Limiter Only:** `RateLimiter` in `src/api/security.py` resets on restart and does not coordinate across workers/instances.
14. **Exact-Match Cache Only (No Semantic Cache):** `QueryCache` hashes `query.strip().lower()`, missing paraphrases (e.g. `"refund policy?"` vs `"what is the refund policy?"`).
15. **No Token Budget Manager / Context Compression:** `build_context_block()` concatenates all `top_k_final` chunks without checking token budget or deduplicating overlapping chunks.
16. **Synchronous Blocking Endpoints:** FastAPI `async def query()` and `async def ingest_file()` call synchronous blocking embedding/FAISS/LLM I/O directly on the asyncio event loop instead of `run_in_threadpool` or async clients.
17. **No Deduplication on Re-Ingestion of Identical `doc_id`:** `RAGPipeline._ingest_documents()` calls `vector_store.add()` without checking if `chunk.doc_id` already exists in `docid_to_faiss_ids`, creating duplicate vectors on re-ingestion.
18. **Missing Code Quality & CI Tooling:** No `pyproject.toml` (`ruff`, `black`, `mypy`), no `.pre-commit-config.yaml`, no `Makefile`, no `.github/workflows/ci.yml`.

### LOW
19. **Vector Index Directory Contains Leftover `pytest_*` Folders:** `data/vector_index/` has `pytest_bm25`, `pytest_temp`, etc. from earlier test runs.
20. **No Request ID Correlation Middleware:** `structlog` is configured, but FastAPI does not bind a per-request `request_id` / OpenTelemetry trace ID into log context.
