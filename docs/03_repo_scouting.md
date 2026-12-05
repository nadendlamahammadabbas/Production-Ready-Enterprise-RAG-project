# Phase 0.4 — GitHub Scouting & Open-Source Comparison

---

## 1. User's 5 Reference Repositories (Verified via Local Code Inspection)

| Project | Stack (Verified) | What to Adopt | What to Avoid | License |
|---|---|---|---|---|
| `vignesh2396/RAG_Thai_Receipt_IBM_Bob` | Streamlit, `requests`, `pydantic`, `tenacity`, IBM IAM, Watsonx Orchestrate Chat API | `tenacity` retries; `thread_id` multi-turn context; clean `.env.template` | Delegating all retrieval externally without local hybrid search/verification | UNVERIFIED (no explicit license checked) |
| `AdaGupta11/BlueprintAI` | Streamlit, `ibm-cloud-sdk-core`, IBM IAM, Orchestrate A2A JSON-RPC 2.0 | A2A `message/send` interoperability pattern | Hardcoded instance/agent UUID URLs; uncached IAM token requests | UNVERIFIED |
| `vignesh2396/Agri_Doctor_IBMBob` | Streamlit, `ibm-cloud-sdk-core`, `bcrypt`/`cryptography`, 9-category `guardrails.py` | 9-category `GuardrailResult` pattern (input/output/PII/audit trail) | Monolithic 900+ line guardrail file; no vector/SQL layer | UNVERIFIED |
| `vignesh2396/rural-healthcare-ai_IBMBob` | Streamlit, LangChain, SQLAlchemy, `scikit-learn` TF-IDF, `utils/guardrails.py`, Docker | Multi-provider LLM factory with fallback; SQLAlchemy persistence; PII redaction | TF-IDF-only retrieval without dense embeddings, RRF, or reranking | UNVERIFIED |
| `vignesh2396/TravelPlannerAgent_IBMBob` | FastAPI (`backend.py`), LangGraph, `google-genai`, Streamlit, `pytest` | FastAPI + Pydantic `field_validator`; stateful agent workflow; dedicated LLM correctness tests | In-memory-only `_sessions` dict; Streamlit UI | UNVERIFIED |

---

## 2. Best Open-Source Projects by Domain (Ranked by License, Activity, Quality & Relevance)

| Rank | Project | Category | Stars / License (Verified) | What to Adopt | What to Avoid |
|---|---|---|---|---|---|
| 1 | **`docling-project/docling`** | Document & Table Extraction | ~71.4K stars · **MIT** | Layout-aware PDF/DOCX parsing, table structure extraction, OCR integration | Heavy transitive deps if deployed in tiny containers (keep behind loader interface) |
| 2 | **`vanna-ai/vanna`** | Text-to-SQL | ~23.8K stars · **MIT** | Schema-aware RAG-to-SQL training & validation concepts | Executing generated SQL without strict read-only AST `SELECT`-only + `LIMIT` + RBAC guard |
| 3 | **`yzhao062/pyod`** | Ledger / Tabular Anomaly Detection | ~10.1K stars · **BSD-2-Clause** | Isolation Forest, ECOD, LOF, and standardized anomaly scoring APIs | Reporting raw anomaly scores without rule-based/human-readable explanations |
| 4 | **`explodinggradients/ragas`** | RAG Evaluation | Active OSS · **Apache-2.0** | Faithfulness, Answer Relevancy, Context Precision/Recall evaluation methodology | Using LLM-judge alone for arithmetic/numeric exact-match checks |
| 5 | **`patronus-ai/financebench`** | Financial QA Benchmark | ~396 stars · **No explicit LICENSE file** | Benchmark question taxonomy (metrics, tables, multi-doc SEC filings) | Bundling benchmark PDFs directly into repo without verifying distribution rights |
| 6 | **`confident-ai/deepeval`** | RAG & Agent Evaluation | Active OSS · **Apache-2.0** | CI threshold assertions (`FaithfulnessMetric`, `ContextualPrecisionMetric`) | Unbounded judge API cost on large suites without deterministic offline fast-gate |

*Note: Before copying any third-party code snippets (even MIT/BSD/Apache), we will record full attribution in `/docs/THIRD_PARTY.md`.*
