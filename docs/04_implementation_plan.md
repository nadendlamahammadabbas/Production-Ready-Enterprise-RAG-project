# Phase 0.5 — Implementation Plan, Gap List & Risk Register

**Target System:** AI Assistant for **Finance Auditing** and **Logistics Management** over Documents + Structured Data.  
**Workflow Rule:** Strict sequential phases (Phase 1 → Phase 11). One feature per commit (Conventional Commits), one branch per phase, merge only on green tests, push to `origin`.

---

## 1. Gap List (Current State vs. Target State)

| Area | Current State (`v1.0.0` General RAG) | Target State (Finance Auditing & Logistics) | Target Phase |
|---|---|---|---|
| **Repo Structure** | `src/api`, `core`, `ingestion`, `retrieval`, `generation`, `guardrails`, `ibm`, `storage` | Add `analytics/` (audit + logistics engines), `agents/` (router + bounded loop), `audit_log/` (hash-chained), Alembic migrations | Phase 1 |
| **Data Model & Benchmark** | SQLite `conversations`, `messages`, `feedback` only | Full relational schema (vendors, customers, POs, GRNs, invoices, payments, GL/journal entries, bank txns, shipments, events, carriers, rate cards, inventory, warehouses, SKUs, documents, findings) + seeded synthetic generator with **10 planted anomaly types** + ground-truth labels | Phase 2 |
| **Ingestion** | PDF/DOCX/TXT/MD/HTML flat text + parent-child chunks | Add XLSX/CSV/EML/image receipt loaders, structured Pydantic extraction (invoices, POs, BoLs, packing lists, bank statements) with per-field confidence + human review queue, first-class table storage (headers/cells/units/caption), parser & chunking ablation | Phase 3 |
| **Routing, SQL & Retrieval** | Hybrid FAISS+BM25+RRF+reranker only | Intent router (RAG vs. safe read-only Text-to-SQL vs. deterministic audit engine vs. bounded multi-hop agent); GraphRAG/CRAG/HyDE ablations; row-level access control | Phase 4 |
| **Audit & Logistics Engines** | None | **Audit:** 3-way match, exact+fuzzy duplicates, split-invoice, Benford, Isolation Forest/PyOD, weekend/round/period-end, vendor-master, bank rec, AP/AR aging, GST/TDS. **Logistics:** OTIF, delay analysis, freight-vs-rate-card, demurrage, turnover, ROP/safety stock, stockout risk, forecasting backtest | Phase 5 |
| **Generation & Numbers Rule** | Basic JSON parse + token-overlap verifier | Strict **Numbers Rule** (`Decimal` + currency + date; every number matched to SQL/pandas tool output or quoted chunk); NLI/judge verifier; `Verified` / `Partially verified` / `Needs review` / `Not enough evidence` badges; fraud-evasion refusal | Phase 6 |
| **Adaptive & Token Opt** | Generic intent/style + SemanticCache | Role-aware formatting (auditor, finance manager, logistics manager, executive; workpaper/chart/exec summary); data-versioned cache keys; never drop numbers/dates/citations during compression | Phase 7 |
| **API & Audit Trail** | Basic API-key / IBM IAM + SQLite | RBAC (`admin`, `auditor`, `finance`, `logistics`, `viewer`), `/findings`, `/reports` (XLSX/PDF workpaper export), append-only hash-chained `audit_log` | Phase 8 |
| **Frontend UI/UX** | Chat + Sources drawer + ASMR audio | Add Findings Board, Document Viewer with highlighted passages, Dashboards (AP aging, anomalies, OTIF, shipment timeline, inventory health), SQL panel, Human-Review Queue, **"Decision Support Only"** notice | Phase 9 |
| **QA & Evaluation** | 75 tests, 55-Q general set | `>= 150` Q&A golden set + FinanceBench-style subset; numeric exact-match, SQL accuracy, per-anomaly-type P/R at fixed review budget *k*; Playwright, Locust, security/SQLi tests | Phase 10 |
| **Deployment & Paper** | Basic Docker + docs | Production Docker + backup/monitoring + audit-rule catalog + `/docs/RESEARCH_SUMMARY.md` | Phase 11 |

---

## 2. Phase Roadmap (Phases 1–11)

- **Phase 1 — Foundation:** Restructure `src/` with `analytics/`, `agents/`, `audit_log/`, `models/`, Alembic setup, CI gates.
- **Phase 2 — Data Model & Synthetic Benchmark:** Relational schema (SQLite dev / Postgres prod), `Decimal` money + currency/date columns, seeded generator with 10 planted anomaly types + ground-truth JSON.
- **Phase 3 — Ingestion:** Docling/layout-aware PDF + XLSX/CSV/EML/image loaders, first-class table store, Pydantic invoice/PO/BoL/bank extraction + human review queue, parser/chunking ablation.
- **Phase 4 — Retrieval, Routing & Agentic Reasoning:** Query router, safe read-only Text-to-SQL (`sqlglot`/AST `SELECT`-only + `LIMIT` + RBAC), bounded agent loop with trace, GraphRAG/CRAG ablations.
- **Phase 5 — Deterministic Audit & Logistics Engines:** Full suite of deterministic financial audit tests (with cited SA/ISA/GST/Ind AS rules) and logistics analytics + forecasting backtest; small-batch LLM explanations.
- **Phase 6 — Generation & Anti-Hallucination:** Numbers Rule verifier, structured `{answer, citations, numbers[{value, source, ref}], confidence, assumptions, limitations}`, fraud-refusal guardrails.
- **Phase 7 — Adaptive Answers & Token Optimization:** Role-aware templates, data-versioned cache keys, number/date-preserving context compression.
- **Phase 8 — Backend API & Hash-Chained Audit Trail:** RBAC, `/findings`, `/reports` (XLSX/PDF export), append-only hash-chained `audit_log`.
- **Phase 9 — Frontend UI/UX:** Findings Board, Dashboards, SQL Transparency Panel, Human-Review Queue, Document Viewer, Decision Support notice.
- **Phase 10 — Testing & Evaluation:** Unit tests for every calculator/rule, `>= 150` golden Q&A + per-anomaly-type P/R at review budget *k*, Playwright, Locust, security/SQLi.
- **Phase 11 — Deployment, Docs & Research Write-Up:** Production Docker, audit-rule catalog, `/docs/RESEARCH_SUMMARY.md`, `CHANGELOG.md`, release tag.

---

## 3. Risk Register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **LLM arithmetic or figure hallucination** | High | Critical | Enforce Numbers Rule: all calculations in deterministic `Decimal` Python/SQL tools; post-gen verifier rejects/flags unmatched figures. |
| **SQL injection or unauthorized data access via Text-to-SQL** | Medium | Critical | Read-only DB role, allow-listed schema, AST SQL parser (`SELECT`-only, single statement, `LIMIT`), row-level org filter, SQL shown in UI. |
| **False-positive overload in anomaly detection** | High | High | Combine deterministic rules + PyOD Isolation Forest + severity scoring + fixed review-budget (`top-k`) evaluation (`AuditCopilot` insight). |
| **Batch-size degradation in LLM explanations** | Medium | Medium | Cap LLM explanation batches (`<= 5` findings per call) as shown in `arXiv:2512.02726`. |
| **Table parsing loss on multi-page financial PDFs** | Medium | High | Store tables as first-class structured records (headers, units, caption, cells) alongside text chunks (`TAT-QA` / `FinSage`). |

---

## 4. Evaluation Plan

1. **Retrieval & QA Metrics:** Hit-Rate@K, MRR, Context Precision/Recall, Faithfulness, Answer Relevancy, Refusal Accuracy, **Numeric Exact-Match**, and **SQL Execution Accuracy** on `>= 150` golden questions (with 95% confidence intervals / sample sizes).
2. **Audit Anomaly Metrics:** Precision, Recall, and F1 **per anomaly type** (global, local, duplicate, split-below-threshold, price mismatch, late delivery, ghost vendor, rate-card overcharge, negative stock, wrong tax) AND **Precision@k** at fixed human review budgets (`k = 10, 25, 50`).
3. **Logistics Forecasting Metrics:** MAE / MAPE / sMAPE vs. naive seasonal baseline on rolling backtests.
