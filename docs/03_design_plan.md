# Phase 0 — System & UI/UX Design Plan

---

## 1. Target System Architecture

```mermaid
flowchart TB
    UI["React + TS + Vite UI<br/>(SSE Streaming, Sources, ASMR Audio)"] --> API["FastAPI Gateway<br/>(IBM IAM / JWT / API Key, Rate Limit, Request ID)"]
    API --> GuardIn["Input & Injection Guardrails<br/>(OWASP LLM01 / LLM02)"]
    GuardIn --> Cache{"Exact + Semantic<br/>Cache (Redis)"}
    Cache -- Hit --> StreamOut["SSE Stream + Stats"]
    Cache -- Miss --> QueryOpt["Query Rewriter & Intent/Style Router<br/>(Small Model)"]
    QueryOpt --> Hybrid["Hybrid Retriever<br/>(Dense Vector + BM25 + RRF)"]
    Hybrid --> Rerank["Cross-Encoder Reranker<br/>+ Relevance Threshold"]
    Rerank -- Below Threshold --> Abstain["Abstain: Not Enough Evidence"]
    Rerank -- Above Threshold --> Budget["Token Budgeter &<br/>Context Compressor"]
    Budget --> LLM["Multi-Provider LLM Router<br/>(Claude / Gemini / OpenAI / Ollama / IBM Orchestrate & Bob)"]
    LLM --> Verify["Post-Generation Faithfulness Verifier<br/>+ Output PII Guardrail"]
    Verify --> Store[("SQLite / Postgres<br/>Conversations & Feedback")]
    Verify --> StreamOut
```

---

## 2. Target Directory Structure

```text
enterprise_rag/
├── src/
│   ├── api/            # FastAPI routes (/chat, /ingest, /documents, /feedback, /health, /metrics, /orchestrate, /bob)
│   ├── core/           # pydantic-settings config, structlog + request IDs, custom exceptions, retries
│   ├── ingestion/      # PDF/OCR, DOCX, MD, HTML, TXT loaders, hash dedup, structure-aware + parent-child chunker
│   ├── retrieval/      # BaseVectorStore (Qdrant/Chroma/FAISS), BM25, RRF, reranker, query rewriter, semantic cache
│   ├── generation/     # Provider interface (Anthropic, Gemini, OpenAI, Ollama), token budgeter, adaptive prompts, verifier
│   ├── guardrails/     # OWASP LLM Top 10 input/context/output guardrails, PII redaction, injection defense
│   ├── evaluation/     # RAGAS/DeepEval runner, golden dataset loader, CI regression gate
│   ├── ibm/            # IBM Cloud IAM, IBM watsonx Orchestrate, IBM Bob integrations
│   └── storage/        # SQLite/Postgres conversation, rolling summary, user preferences, feedback
├── frontend/           # React + TypeScript + Vite + Tailwind + Vitest
├── tests/              # unit/, integration/, e2e/ (Playwright), security/, load/
├── docs/               # 00_audit.md, 01_reference_analysis.md, 02_implementation_plan.md, 03_design_plan.md, ADRs
├── scripts/            # ingest_cli.py, run_eval.py, backup_vectors.py
├── docker/             # Production Dockerfile(s) + docker-compose.yml
├── .github/workflows/  # CI pipeline (lint, mypy, pytest >= 80% coverage, eval gate)
├── pyproject.toml      # ruff, black, mypy, pytest config
└── Makefile
```

---

## 3. Hallucination Control & Token Optimization Design

1. **Anti-Hallucination Pipeline:**
   - **Pre-Generation:** Relevance threshold gate — if max reranker score < threshold, skip LLM and return `"Not enough evidence"` with a clarifying question.
   - **During Generation:** Low temperature (`0.0–0.2`), strict JSON schema (`answer`, `citations[]`, `confidence`, `used_chunks`), explicit `[source, page]` citation requirement.
   - **Post-Generation:** Claim-level faithfulness verifier scores each sentence against `used_chunks`; unsupported sentences are flagged/dropped, surfacing a **`Verified`**, **`Partially verified`**, or **`Not enough evidence`** badge in the UI.
2. **Token Optimization:**
   - **Context Budget Manager:** Enforces max context tokens per model; deduplicates overlapping parent/child chunks; trims lowest-ranked sentences first.
   - **Rolling Summary:** Summarizes older turns beyond a configurable window instead of re-sending full chat history.
   - **Two-Tier Caching:** Exact Redis hash cache + embedding-similarity semantic cache.
   - **Model Tiering:** Lightweight/fast model for query rewriting & intent classification; primary model only for final grounded synthesis.

---

## 4. Frontend UI/UX Design Tokens & Aesthetic Direction

- **Layout:** ChatGPT/Claude-inspired 2-column layout — collapsible left sidebar (conversations, search, document manager, IBM Bob/Orchestrate mode selector), centered `max-w-3xl` chat column, sticky composer with file attach + style selector + stop-generation button, collapsible **Sources** drawer with highlighted cited passages, and a toggleable **Dev Stats** popover (tokens, cache hit, latency).
- **Color System (Zero Neon / Zero Rainbow Gradients):**
  - *Light Theme:* Warm alabaster background (`#FAF9F6`), soft stone surfaces (`#F2EFE9`), crisp ink text (`#1A1917`), muted slate-indigo accent (`#3B5BDB` / `#2F4F6F`), hairline borders (`#E4E0D8`).
  - *Dark Theme:* Deep charcoal-slate (`#141517`), elevated graphite (`#1C1E22`), warm off-white text (`#ECEAE4`), muted slate-blue accent (`#6B8AFE`), subtle borders (`#2A2D34`).
- **Surface Hierarchy:**
  - *Minimalism* in the main chat stream (generous whitespace, clean typography).
  - *Glassmorphism* reserved strictly for overlays, sidebar drawer, and modals (`backdrop-filter: blur(12px)`, 1px hairline border, soft shadow).
  - *Restrained Maximalism* limited to the empty/landing state (editorial typography, layered capability cards, suggested starter prompts).
- **Motion & ASMR Audio:**
  - `150–250ms` cubic-bezier micro-interactions; automatically disabled when `prefers-reduced-motion: reduce`.
  - Soft Web Audio API synthesized UI cues (send, receive chime, copy click, panel toggle) with master mute + volume slider, **off by default** for reduced-motion/accessibility users.
- **Accessibility:** WCAG AA contrast, full keyboard navigation (`/` search, `Cmd/Ctrl+K` command/new chat, `Esc` stop), semantic landmarks, `aria-live` streaming regions.
