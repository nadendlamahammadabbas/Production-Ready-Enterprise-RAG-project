# Phase 0.3 — Institution & Industry Problem Landscape

All references below are grounded in official standard-setter, regulatory, and multilateral sources.

---

## 1. Auditing & Financial Reporting Standards / Regulators

| Body | Official Reference / Standard | Documented Real-World Problem | How Our System Addresses It |
|---|---|---|---|
| **IAASB** | **ISA 240** (*Fraud in an Audit*), **ISA 530** (*Audit Sampling*), **ISA 315/330** (<https://www.iaasb.org>) | Traditional audits rely on **sampling** (ISA 530) rather than 100% population testing, leaving split-below-threshold fraud and subtle journal-entry anomalies undetected; false-positive overload wastes scarce audit hours. | Deterministic full-population testing (duplicates, split invoices, Benford, Isolation Forest) + small-batch prioritized explanations + explicit *"flags for human review"*. |
| **PCAOB** | PCAOB Auditing Standards (<https://pcaobus.org>) | Inspection reports repeatedly cite insufficient audit evidence, unverified management-prepared spreadsheets, and lack of clear documentation trails. | Append-only, hash-chained audit log of every query, SQL statement, retrieved passage, and finding; exportable XLSX/PDF workpapers. |
| **ICAI & NFRA (India)** | Standards on Auditing (**SA 240**, **SA 530**), **Ind AS** (converged IFRS, e.g. Ind AS 2 Inventory, Ind AS 115 Revenue), NFRA Audit Quality Reports | NFRA orders highlight failures in three-way verification, related-party/ghost-vendor checks, and reconciliation between books and tax filings. | Versioned, source-cited rule catalog covering 3-way match, vendor-master checks, period-end postings, and Ind AS/SA references. |
| **COSO** | *Internal Control — Integrated Framework (2013)* | Control Activities and Monitoring fail when purchase orders, goods receipts, and invoices sit in disconnected silos. | Unified relational schema + cross-document reconciliation + continuous monitoring dashboards. |
| **GST Council / NIC (India)** | **GST e-Invoice (IRN/QR)** & **e-Way Bill** portals | Discrepancies between purchase registers, e-invoices (IRN), Input Tax Credit (ITC), and physical movement of goods (e-way bills for shipments > ₹50,000) cause tax leakage and compliance penalties. | Structured extraction of GSTIN/IRN/HSN/tax rates + deterministic GST/TDS & e-way-bill-to-shipment cross-checks. |

---

## 2. Logistics & Global Supply Chain Standards

| Body | Official Reference | Documented Real-World Problem | How Our System Addresses It |
|---|---|---|---|
| **World Bank** | **Logistics Performance Index (LPI 2023)** (<https://lpi.worldbank.org>) | Customs clearance delays, port turnaround variability, poor tracking/tracing, and lack of end-to-end shipment visibility drive working-capital lockup. | Shipment event timeline, OTIF & transit-time delay analytics, and customs/bill-of-lading document extraction. |
| **ICC** | **Incoterms® 2020** (<https://iccwbo.org>) | Misinterpretation of risk/cost transfer rules (e.g., FCA vs. DDP, DPU, CIF/CIP insurance) leads to unexpected freight, insurance, and **demurrage** disputes. | RAG over Incoterms/contracts paired with deterministic freight-vs-rate-card reconciliation and demurrage exposure tracking. |
| **UNCTAD** | *Review of Maritime Transport* / Trade Facilitation | Paper-heavy customs documentation (bills of lading, packing lists, commercial invoices) causes clearance delays and billing errors. | Layout-aware + OCR PDF/image extraction into validated Pydantic schemas with per-field confidence and human-review queues. |

---

## 3. Public Benchmark Datasets Identified

1. **FinanceBench** (`patronus-ai/financebench`): 150 open-book SEC 10-K/10-Q financial QA pairs (note: no explicit LICENSE file in repo; check terms before bundling).
2. **Gronewald et al. Synthetic General Ledger** (DFKI, *Data in Brief*): Balanced double-entry synthetic ledgers with labeled anomalies.
3. **DataCo Smart Supply Chain Dataset** (Kaggle public dataset, ~180k records): Order, scheduled vs. actual shipping days, late-delivery status, and regional sales metrics.
