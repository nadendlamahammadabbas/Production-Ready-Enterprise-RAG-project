# Phase 0 — Reference Projects & Authoritative Standards Analysis

**Date:** 2026-12-04  
**Method:** All 5 reference GitHub repositories were cloned locally into scratch storage and inspected directly at the file level. Only verified code/dependencies are reported below.

---

## 1. Reference Repository Comparison

| Project | Verified Stack | What It Does Best | What Is Weak | What We Should Adopt | What We Should Avoid |
|---|---|---|---|---|---|
| **`vignesh2396/RAG_Thai_Receipt_IBM_Bob`** | Python, Streamlit, `requests`, `pydantic`, `tenacity`, IBM Cloud IAM (`iam.cloud.ibm.com/identity/token`), IBM watsonx Orchestrate Chat API (`/v1/chat/{agent_uuid}`) | Clean `.env.template`; `tenacity` retries; multi-turn `thread_id` session handling; mobile-responsive Streamlit UI; unit tests (`tests/test_app.py`). | No local retrieval/chunking/reranking (delegates all RAG to external Orchestrate); Streamlit-only UI (no React/SSE streaming). | Multi-turn `thread_id` tracking for Orchestrate; clean `.env.example` conventions; `tenacity` retry wrappers. | Relying solely on external Orchestrate for retrieval without local hybrid search/evaluation. |
| **`AdaGupta11/BlueprintAI`** | Python, Streamlit, `requests`, `python-dotenv`, `ibm-cloud-sdk-core`, IBM Cloud IAM, IBM watsonx Orchestrate A2A JSON-RPC 2.0 (`message/send`) | Demonstrates watsonx Orchestrate A2A JSON-RPC 2.0 `message/send` payload format; includes `discover_agents.py` and `test_connection.py` utilities. | Hardcoded `AGENT_URL` with instance/agent UUIDs in `orchestrate_client.py`; requests a new IAM token on every call (no caching); no RAG/vector retrieval; no unit tests. | Support A2A JSON-RPC 2.0 (`message/send`) as an optional Orchestrate transport mode alongside `/v1/orchestrate/runs`. | Hardcoding instance URLs/UUIDs in source code; uncached IAM token requests. |
| **`vignesh2396/Agri_Doctor_IBMBob`** | Python, Streamlit, `ibm-cloud-sdk-core`, `Pillow`, `numpy`, `bcrypt`, `cryptography`, 9-category `guardrails.py` (904 lines), `metrics.py`, `credential_manager.py` | Comprehensive 9-category `GuardrailResult` engine (Input, Output, Tool, Data/PII, Security/Prompt-Injection, Operational, HITL, Multi-Agent, Ethical/Audit); structured audit trail; `bcrypt`/`cryptography` credential protection. | No vector/BM25 RAG pipeline; Streamlit-only UI; limited test coverage (`test_agent.py` only). | 9-category `GuardrailResult` pattern (especially Input prompt-injection checks, Output PII/secret redaction, Operational limits, and structured audit trail). | Monolithic 900+ line guardrail file without modular separation or unit tests per category. |
| **`vignesh2396/rural-healthcare-ai_IBMBob`** | Python, Streamlit, LangChain (`langchain`, `langchain-google-genai`, `langchain-openai`, `langchain-groq`), SQLAlchemy, `scikit-learn` TF-IDF, `pypdf`, `utils/guardrails.py`, `Dockerfile`, `docker-compose.yml`, `pytest` | Multi-provider `llm_factory.py` with fallback; SQLite/SQLAlchemy persistence; 9-category guardrails with PII redaction; Docker setup; structured `tests/test_unit.py` + `tests/test_cases.md`. | In-memory TF-IDF `_SimpleRetriever` (no dense embeddings, no FAISS/Qdrant, no cross-encoder reranking, no RRF); Streamlit-only UI. | Multi-provider LLM factory with provider fallback; SQLAlchemy/SQLite persistence for conversations & feedback; PII + injection guardrail patterns. | In-memory TF-IDF-only retrieval (too weak for semantic enterprise queries). |
| **`vignesh2396/TravelPlannerAgent_IBMBob`** | Python, FastAPI (`backend.py`), LangGraph (`langgraph`), `google-genai`, Streamlit (`app.py`), `httpx`, `pydantic`, `pytest` (`test_travel_planner.py`, `test_llm_agent_correctness.py`) | Clean FastAPI + Pydantic `field_validator` API layer; LangGraph stateful workflow; dedicated `test_llm_agent_correctness.py` evaluation test suite with HTML report. | In-memory `_sessions` dict (lost on restart); no RAG/document ingestion; Streamlit UI instead of React/TypeScript. | FastAPI + Pydantic v2 validation; dedicated LLM correctness/quality test suite in CI; stateful workflow orchestration concepts. | In-memory-only session storage; Streamlit UI for a ChatGPT/Claude-grade UX target. |

---

## 2. Authoritative Standards & Framework References

1. **OWASP Top 10 for Large Language Model Applications (OWASP GenAI Security Project):**  
   - URL: <https://genai.owasp.org/llm-top-10/> (Project root: <https://genai.owasp.org/>)  
   - **Applied Controls:**
     - *LLM01 (Prompt Injection):* Input sanitization + indirect prompt-injection filtering on retrieved chunks before prompt assembly.
     - *LLM02 (Sensitive Information Disclosure):* PII/secret scanning & redaction on inputs, retrieved context, and outputs.
     - *LLM05 (Improper Output Handling):* Strict JSON schema validation + HTML/Markdown sanitization in frontend.
     - *LLM06 (Excessive Agency) & LLM10 (Unbounded Consumption):* Tool execution allowlists, token budgets, file-size/type limits, rate limiting.
     - *LLM09 (Misinformation / Hallucinations):* Grounding-only prompts, relevance-threshold abstention, and post-generation faithfulness verification.

2. **RAGAS (Retrieval-Augmented Generation Assessment):**  
   - URL: <https://docs.ragas.io/> (via <https://ragas.io>)  
   - **Key Metrics Adopted:** Faithfulness (claim-level support vs. retrieved context), Answer Relevancy, Context Precision (ranking relevant chunks higher), Context Recall (coverage against ground-truth reference).

3. **DeepEval (Confident AI):**  
   - URL: <https://deepeval.com/> / <https://www.confident-ai.com/>  
   - **Key Metrics Adopted:** `FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualPrecisionMetric`, `ContextualRecallMetric`, `ContextualRelevancyMetric`, plus CI regression thresholds.
