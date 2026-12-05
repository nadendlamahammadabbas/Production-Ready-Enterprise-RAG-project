# Phase 0.2 — Literature Review & Research Gaps

Every paper below was verified via web/arXiv search. Publication venue/status (peer-reviewed vs. preprint) is explicitly noted.

---

## 1. Financial QA & Financial RAG

| Paper / ID | Venue / Type | Problem & Method | Dataset & Metrics | Key Results & Limitations | What We Adopt |
|---|---|---|---|---|---|
| **FinanceBench** (`arXiv:2311.11944`, Islam et al., Patronus AI / Stanford / Contextual AI) | Preprint / Benchmark | Evaluates LLMs on open-book financial QA over real SEC filings. | 10,231 questions (150-question open subset) over 10-K/10-Q filings; Exact Match / Human Eval. | GPT-4-Turbo with retrieval failed ~81% of questions due to retrieval misses, table parsing errors, and arithmetic hallucinations. | Never let the LLM do arithmetic; treat table extraction and numeric verification as first-class. |
| **FinQA** (Chen et al., EMNLP 2021) | Peer-reviewed (EMNLP) | Numerical reasoning over financial text + tables via program synthesis. | 8,281 QA pairs from S&P 500 earnings reports; Execution & Program Accuracy. | Separating symbolic program execution from text retrieval drastically reduces math errors vs. end-to-end text generation. | Deterministic Python/SQL calculation tools instead of LLM mental math. |
| **TAT-QA** (Zhu et al., ACL 2021) | Peer-reviewed (ACL) | Hybrid tabular + textual QA requiring arithmetic, counting, and span extraction. | 16,552 questions over 2,757 financial report hybrids; EM & F1. | Models struggle when table headers/units are separated from cell values during chunking. | Store table structure, headers, units, and captions alongside raw cells. |
| **FinAgentBench** (`arXiv:2508.14052`) | Preprint (2025) | Evaluates **agentic retrieval** in financial QA: two-stage document-type identification followed by chunk localization. | S&P 500 corporate disclosures; Document-selection & chunk-localization accuracy. | Multi-step agentic routing outperforms single-shot dense retrieval on complex multi-document filings. | Two-stage routing (doc-type/metadata filter -> chunk localization) + bounded agent loop. |
| **FinSage** (`arXiv:2504.14493`) | Peer-reviewed (ACM CIKM) | Multi-aspect RAG for multimodal financial filings (text, tables, charts) using sparse-dense retrieval + HyDE + DPO-tuned reranking. | Benchmarked on FinanceBench and financial filings; Accuracy & Recall. | Multi-path retrieval (sparse + dense + metadata) + reranking beats single-path baselines on financial QA. | Sparse + dense + metadata filtering + reranking; evaluate HyDE via ablations before keeping. |

---

## 2. Audit, Ledger Anomaly Detection & Fraud

| Paper / ID | Venue / Type | Problem & Method | Dataset & Metrics | Key Results & Limitations | What We Adopt |
|---|---|---|---|---|---|
| **AuditCopilot** (`arXiv:2512.02726`, Kadir et al., DFKI) | Preprint (2025) | Tests LLMs vs. rule-based Journal Entry Tests (JETs) and classical ML on double-entry bookkeeping fraud/anomalies. | Synthetic & anonymized real ledgers; Precision, Recall, F1, explanation quality. | Rule-based JETs suffer massive false-positive overload; LLMs provide strong explanations, **but** reliability degrades with large batch sizes. | Use deterministic detectors for scale + LLM explanations in **small batches** only. |
| **Automating Financial Statement Audits with LLMs** (`arXiv:2506.17282`, Wang et al.) | Preprint (2025) | 5-stage benchmark evaluating LLMs on full financial statement audits and accounting standard mapping. | Hybrid real financial tables + synthetic transactions. | LLMs spot obvious transaction anomalies, but fail to reliably cite exact accounting standards or execute end-to-end audits autonomously. | Position output strictly as **"flags for human review"** with deterministic rule citations. |
| **Synthetic General Ledger Data for Audit Analytics** (Gronewald, Stephan, Rombach, Fettke — DFKI, *Data in Brief*) | Peer-reviewed (*Data in Brief*) | Generates realistic multi-year double-entry general ledger benchmarks with planted anomalies due to corporate data privacy. | Multi-year balanced posting lines + labeled anomaly types. | Enables reproducible benchmarking of anomaly detectors without exposing real company PII. | Build a seeded synthetic generator with **planted, labeled anomaly types** (global, local, duplicate, split, etc.). |
| **PyOD / Unsupervised Outlier Detection** (Zhao et al., JMLR / `yzhao062/pyod`) | Peer-reviewed (JMLR) | Isolation Forest, Autoencoders, and ensemble outlier detection on tabular financial/operational data. | Multi-domain tabular benchmarks; ROC-AUC, Precision@k. | Combining statistical rules (Benford's Law, z-score) with Isolation Forest improves recall across diverse anomaly shapes. | Combine deterministic rules + Benford + Isolation Forest with per-flag explanations. |

---

## 3. Logistics & Supply Chain Management

| Paper / ID | Venue / Type | Problem & Method | Dataset & Metrics | Key Results & Limitations | What We Adopt |
|---|---|---|---|---|---|
| **LLMs for Supply Chain Management** (`arXiv:2505.18597`, Wang et al.) | Preprint (2025) | Evaluates domain-specialized SCM LLMs + RAG on supply chain exams, the Beer Game, and multi-agent dynamics. | Supply chain exams + Beer Game simulation. | RAG-grounded LLMs replicate classical bullwhip dynamics and outperform ungrounded models on operational policy QA. | Ground logistics recommendations in live inventory/shipment SQL data + policy RAG. |

---

## 4. RAG Foundations & Evaluation

| Paper / ID | Venue / Type | Core Contribution | What We Adopt |
|---|---|---|---|
| **RAG Survey** (`arXiv:2312.10997`, Gao et al.) | Preprint / Survey | Categorizes Naive, Advanced, and Modular RAG (routing, query rewrite, compression, verification). | Modular router architecture separating RAG, SQL, and deterministic engines. |
| **Self-RAG** (`arXiv:2310.11511`, Asai et al., ICLR 2024) | Peer-reviewed (ICLR) | Uses reflection tokens to decide *when* to retrieve and verify factual support. | Post-generation claim verification & abstention (`Verified` / `Not enough evidence`). |
| **CRAG** (`arXiv:2401.15884`, Yan et al.) | Preprint (2024) | Retrieval evaluator classifies retrieved context as Correct / Ambiguous / Incorrect and triggers corrective refinement. | Relevance-threshold gate + corrective query refinement before generation. |
| **GraphRAG** (`arXiv:2404.16130`, Edge et al., Microsoft Research) | Preprint (2024) | Hierarchical entity-relationship knowledge graph for global/multi-hop sensemaking. | Evaluate lightweight entity-graph links (`vendor <-> PO <-> shipment <-> invoice`) via ablations in Phase 4. |
| **RAGAS / DeepEval** (`docs.ragas.io`, `deepeval.com`) | Open-source Frameworks | Component-wise Faithfulness, Answer Relevancy, Context Precision, Context Recall. | Automated CI quality gate extended with numeric exact-match & per-anomaly audit metrics. |

---

## 5. Research Gaps Ranked by Feasibility (What This Project Addresses)

1. **Rank 1 (Highest Feasibility) — Deterministic Numeric Provenance & Anti-Hallucination:** Most RAG systems let LLMs compute or paraphrase numbers (`FinanceBench` failure mode). Enforcing a strict **Numbers Rule** (every figure tied to SQL/pandas or a quoted source + post-generation numeric verifier) directly solves this.
2. **Rank 2 — Type-Aware Audit Evaluation Under Fixed Review Budgets:** Academic anomaly detectors report overall AUC, ignoring that human auditors can only review top-*k* flags. Evaluating precision/recall **per anomaly type** and **at fixed review budget *k*** addresses real audit bottlenecks.
3. **Rank 3 — Cross-Document & Cross-Modal Reconciliation (3-Way Match + Freight Rate Cards):** Linking unstructured PDFs/invoices/bills of lading to structured SQL ledgers and rate cards closes the gap between text-only RAG and tabular SQL analytics.
4. **Rank 4 — Table-First Ingestion & Indian/Multilingual Invoice Formats (GST/IRN/e-Way Bill):** Preserving table headers, units, and Indian GST/TDS invoice fields with per-field confidence + human review queue.
5. **Rank 5 — Batch-Size-Safe LLM Audit Explanations:** Addressing `AuditCopilot`'s finding that LLM reliability drops on large batches by using deterministic detectors for full-population scanning and small-batch LLM summarization for explanations.
