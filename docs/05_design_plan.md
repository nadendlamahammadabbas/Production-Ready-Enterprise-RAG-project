# Phase 0.5 — Target System & UI/UX Design Plan

---

## 1. Target Architecture

```mermaid
flowchart TB
    UI["React + TS UI (Chat, Findings Board, Dashboards, SQL Panel, Review Queue)"] --> API["FastAPI Gateway (JWT / IBM IAM + RBAC + Rate Limit)"]
    API --> AuditLog[("Append-Only Hash-Chained Audit Log")]
    API --> GuardIn["OWASP Guardrails (Injection, PII Masking, Fraud Refusal)"]
    GuardIn --> Router{"Query Router<br/>(Small Model / Rules)"}
    Router -- Policy / Docs --> RAG["Hybrid RAG (FAISS + BM25 + RRF + Reranker + Table Store)"]
    Router -- Numeric / KPI --> SQL["Safe Text-to-SQL (SELECT-only AST, Allow-list, Row-level RBAC)"]
    Router -- Audit / Logistics --> Engines["Deterministic Engines (Decimal Audit Rules + PyOD + Logistics/Forecast)"]
    Router -- Multi-hop --> Agent["Bounded Agent Loop (Plan -> Tool -> Verify, max steps)"]
    RAG & SQL & Engines & Agent --> Budget["Token Budgeter (Never drops numbers/dates/citations)"]
    Budget --> LLM["Provider Router (Anthropic / Gemini / OpenAI / Ollama / IBM Bob & Orchestrate)"]
    LLM --> Verifier["Numbers Rule & Faithfulness Verifier (Decimal + NLI/Judge)"]
    Verifier --> UI
```

---

## 2. Key Architecture Decision Records (ADRs Tied to Phase 0 Literature)

- **ADR-101 (Deterministic `Decimal` Analytics & Numbers Rule):** Tied to *FinanceBench* (`arXiv:2311.11944`), *FinQA* (EMNLP 2021), and *Automating Financial Statement Audits* (`arXiv:2506.17282`). LLMs fail ~81% on open-book financial QA largely due to calculation and table errors; therefore all arithmetic runs in unit-tested `Decimal` Python/SQL functions with currency + date metadata, and the post-generation verifier rejects or flags any ungrounded number.
- **ADR-102 (First-Class Table Extraction & Storage):** Tied to *TAT-QA* (ACL 2021) and *FinSage* (`arXiv:2504.14493`). Tables lose headers and units when split as plain text; we store structured table JSON (headers, units, caption, cells) alongside summary + cell-level index entries.
- **ADR-103 (Deterministic Full-Population Detection + Small-Batch LLM Explanations):** Tied to *AuditCopilot* (`arXiv:2512.02726`) and *PyOD* (`yzhao062/pyod`). Rule-based JETs + Isolation Forest scan 100% of ledger/shipment rows; the LLM only explains/prioritizes top-ranked flags in small batches (`<= 5` items) and outputs are labeled *"flags for human review — decision support only"*.
- **ADR-104 (Seeded Synthetic Benchmark with Planted Anomaly Types):** Tied to *Gronewald et al.* (DFKI, *Data in Brief*). Enables reproducible per-anomaly-type and fixed-review-budget (`Precision@k`) evaluation without exposing real corporate/personal data.
- **ADR-105 (Safe Read-Only Text-to-SQL + Allow-Listed Schema):** Tied to *FinAgentBench* (`arXiv:2508.14052`) and *RAG Survey* (`arXiv:2312.10997`). Numeric/aggregation queries route to AST-validated `SELECT`-only SQL over an allow-listed schema with mandatory `LIMIT` and tenant filtering, displaying the generated SQL in the UI for auditability.
- **ADR-106 (Append-Only Hash-Chained Audit Trail):** Tied to *PCAOB* / *NFRA* audit-evidence standards. Every query, generated SQL, accessed document, and user disposition on findings is SHA-256 hash-chained for tamper evidence.

---

## 3. Core Relational Data Model (Phase 2 Target)

- **Master Data:** `organizations`, `vendors`, `customers`, `carriers`, `warehouses`, `skus`, `rate_cards`
- **Procure-to-Pay (Audit):** `purchase_orders`, `po_lines`, `goods_receipts`, `invoices`, `invoice_lines`, `payments`, `general_ledger_entries`, `bank_transactions`
- **Order-to-Cash & Logistics:** `shipments`, `shipment_events`, `inventory_balances`
- **RAG, Governance & Audit:** `documents`, `extracted_tables`, `human_review_queue`, `findings`, `audit_log`, `conversations`, `messages`, `feedback`
- **Monetary Rule:** Every monetary column stores `amount` as `NUMERIC(18, 4)` (mapped to Python `Decimal`), `currency` (`ISO 4217`, e.g. `INR`, `USD`), and `effective_date` (`DATE`).

---

## 4. UI/UX Design Plan (Phase 9 Target)

- **Navigation & Surfaces:** Retain the restrained warm-neutral ChatGPT/Claude layout (light `#FAF9F6` / dark `#141517`, muted slate-indigo `#3B5BDB`/`#6B8AFE`, zero neon, glassmorphism on sidebar/overlays, Web Audio ASMR UI cues off by default for reduced-motion) and add workspace tabs:
  1. **Chat & Citations** (streaming, Markdown/tables, SQL Transparency drawer, Verification Badge, `"Decision Support Only — Not an Audit Opinion"` banner)
  2. **Findings Board** (filterable by severity, rule, anomaly type, status; export to XLSX/PDF workpaper)
  3. **Analytics Dashboards** (AP Aging, Anomaly Breakdown, Carrier OTIF & Delay Timeline, Inventory Health & Stockout Risk)
  4. **Document Viewer & Human Review Queue** (highlighted cited passages + low-confidence extracted fields awaiting human sign-off)
