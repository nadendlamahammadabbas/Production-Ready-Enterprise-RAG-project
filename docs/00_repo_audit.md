# Phase 0.1 — Repository Audit (Finance Auditing & Logistics Management Readiness)

**Date:** 2026-12-05  
**Target Domain:** AI Assistant for **Finance Auditing** and **Logistics Management** over **unstructured documents AND structured relational data**.  
**Baseline Commit Inspected:** `c6600ba` (`main`, `v1.0.0` + greeting handler).

---

## 1. Current Architecture & Assets

| Layer | Current Modules | What Exists Today |
|---|---|---|
| **API & Auth** | `src/api/main.py`, `ibm_router.py`, `security.py`, `dependencies.py`, `schemas.py` | FastAPI (`/query`, `/chat` SSE, `/ingest`, `/documents`, `/conversations`, `/feedback`, `/orchestrate/*`, `/bob/*`, `/health*`, `/metrics`); API Key + IBM Cloud IAM JWT (`hybrid`); sliding-window rate limiter; `RequestIDMiddleware`. |
| **Core** | `src/core/`, `src/config.py`, `src/monitoring/` | `pydantic-settings` config, `structlog` JSON logging, Prometheus metrics, `RAGBaseException` hierarchy. |
| **Ingestion** | `src/ingestion/document_loader.py`, `chunker.py` | Loaders for PDF (`pypdf` + optional `pytesseract`), DOCX, HTML, TXT, MD; size & magic-byte validation; structure-aware + parent-child chunking (600/1600 chars). |
| **Retrieval & Vector Store** | `src/retrieval/retriever.py`, `reranker.py`, `query_processor.py`, `src/vectorstore/` | FAISS `IndexFlatIP` (`metadata.json`) + `BM25Okapi` + RRF (`k=60`) + `ms-marco-MiniLM-L-6-v2` reranker + relevance-threshold abstention. |
| **Generation & Guardrails** | `src/generation/`, `src/guardrails/engine.py` | Anthropic/Ollama + `FallbackGenerator`; `AdaptiveAnswerPlanner`; `TokenBudgetManager`; `FaithfulnessVerifier`; OWASP LLM01/02/05 `GuardrailEngine`. |
| **Storage & Cache** | `src/storage/database.py`, `src/cache/` | SQLite WAL (`conversations`, `messages`, `feedback`); Redis exact cache + in-memory `SemanticCache`. |
| **Frontend** | `frontend/src/` | React + TS + Vite + Tailwind ChatGPT/Claude-style UI, ASMR Web Audio, Sources drawer, light/dark tokens, Vitest. |
| **Evaluation & Tests** | `src/evaluation/evaluator.py`, `tests/` | 75 pytest tests (86.58% coverage) + 2 Vitest tests; 55-question general enterprise golden set. |

---

## 2. Severity-Ranked Gaps, Bugs, Hallucination Sources & Security Risks

### CRITICAL (Must Fix for Finance Auditing & Logistics)
1. **No Structured Relational Data Model or Deterministic Analytics Engine:** There is no SQL schema for `vendors`, `customers`, `purchase_orders`, `goods_receipts`, `invoices`, `payments`, `general_ledger`/`journal_entries`, `bank_transactions`, `shipments`, `carriers`, `rate_cards`, `inventory`, `warehouses`, or `SKUs`. All queries hit unstructured text chunks only.
2. **No Numbers Rule / Deterministic Arithmetic Enforcement:** `ClaudeGenerator` and `OllamaGenerator` let the LLM read raw numbers from chunks and summarize/compute freely without `Decimal` currency/date verification or SQL/pandas tool provenance. High risk of arithmetic/rounding hallucinations (violates FinanceBench & AuditCopilot findings).
3. **No Query Router or Safe Text-to-SQL Engine:** Numeric/tabular questions (e.g., *"What is total AP aging > 60 days for Vendor X?"*, *"Which shipments missed OTIF?"*) cannot route to read-only, allow-listed, SQL-parsed `SELECT` queries.
4. **No Deterministic Audit or Logistics Rules Engine:** Missing three-way match (PO vs. GRN vs. Invoice), exact/fuzzy duplicate invoice detection, split-below-threshold detection, Benford's Law, Isolation Forest / PyOD anomaly flags, bank reconciliation, GST/TDS checks, OTIF, freight-vs-rate-card reconciliation, demurrage, safety stock, and forecasting.
5. **No Invoice / PO / Bill-of-Lading / Bank-Statement Structured Extraction:** `DocumentLoader` extracts flat text; no XLSX/CSV/EML/image receipt loaders, no table-as-first-class-object storage (headers, cell values, units, caption), and no Pydantic per-field confidence + human review queue.
6. **No Append-Only Hash-Chained Audit Log or RBAC:** Current auth has no role separation (`admin`, `auditor`, `finance`, `logistics`, `viewer`), no per-organization isolation beyond optional namespace prefixing, and no tamper-evident hash-chained audit trail of queries, SQL executed, documents accessed, and findings.

### HIGH
7. **Post-Generation Verifier Does Not Enforce Numeric Exact-Match Against Tool Outputs:** `FaithfulnessVerifier` checks token overlap and integer presence in chunks, not `Decimal` exact-match against SQL/analytics tool outputs or currency/date pairing.
8. **No Planted-Anomaly Synthetic Benchmark or Type-Aware Audit Evaluation:** Current `data/eval/golden_dataset.json` has 55 general Q&A pairs; lacks >= 150 domain questions, planted/labeled ledger & logistics anomalies, per-anomaly-type precision/recall, and fixed-review-budget (top-k) evaluation.
9. **No Domain UI Surfaces:** `frontend/` has chat + Sources drawer, but lacks Findings Board, Document Viewer with highlighted cited passages, AP Aging / Anomaly / OTIF / Shipment Timeline / Inventory Dashboards, SQL transparency panel, Human-Review Queue, and explicit **"Decision Support Only — Not an Audit Opinion"** notice.
10. **No XLSX/PDF Audit Workpaper Export:** Cannot export findings with evidence and source references into `.xlsx` or `.pdf` workpapers.
11. **Missing `Decimal` Precision & Currency/Date Metadata:** Monetary values are not modeled with `Decimal` + `currency` + `effective_date` anywhere in the codebase.

### MEDIUM
12. **Table Chunking Fragility:** `RecursiveChunker` keeps Markdown tables inside text blocks, but large multi-row tables split across chunks lose column headers and have no cell-level indexing.
13. **Cache Key Not Versioned by Data/Rules Snapshot:** `QueryCache` and `SemanticCache` invalidate only on `ingest`/`delete`, not when structured DB tables or versioned audit rules change.
14. **Rate Limiter Is Process-Local:** In-memory `RateLimiter` does not coordinate across multiple workers.
15. **No Alembic Migrations:** `SQLiteStorage` creates tables via raw `CREATE TABLE IF NOT EXISTS` scripts instead of versioned Alembic migrations targeting Postgres + SQLite.

### LOW
16. **Untracked Dev DB Files in Working Tree:** `data/enterprise_rag.db*` created during local runs should be ignored in `.gitignore`.
17. **No `docs/THIRD_PARTY.md` Attribution File:** Need formal license & attribution tracking for any adopted open-source ideas/patterns.
