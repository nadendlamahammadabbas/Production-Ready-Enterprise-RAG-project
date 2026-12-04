# Phase 0 — Implementation Plan & Gap Analysis

**Target Repository:** `https://github.com/nadendlamahammadabbas/Production-Ready-Enterprise-RAG-project`  
**Workflow Rule:** Execute one phase at a time (code + tests + docs + Conventional Commit on a feature branch, merged to `main` after tests pass, pushed to `origin`).

---

## 1. Gap List (Current State vs. Target State)

| Area | Current State | Target State | Phase |
|---|---|---|---|
| **Repo & Tooling** | No `.git`, no linter/type-checker, no CI, flat `src/` | Git initialized + `origin` remote; `api/`, `core/`, `ingestion/`, `retrieval/`, `generation/`, `guardrails/`, `evaluation/`, `frontend/`, `tests/`, `docs/`, `scripts/`; `ruff`, `black`, `mypy`, `pre-commit`, `Makefile`, GitHub Actions CI (`>= 80%` coverage gate) | Phase 1 |
| **Ingestion** | Basic `pypdf`/`docx`/`html`/`txt`; fixed char chunking; no OCR; no duplicate-chunk guard | OCR fallback for scanned PDFs; file size/MIME validation; content-hash dedupe; structure-aware + parent-child chunking; swappable vector store interface (Qdrant/Chroma/FAISS) | Phase 2 |
| **Retrieval** | Hybrid FAISS+BM25 + RRF + MiniLM cross-encoder; always returns >= 1 chunk | Toggleable query rewriting (chat history), multi-query/HyDE, metadata filters; upgraded reranker (`bge-reranker` / configurable); hard relevance threshold abstention | Phase 3 |
| **Generation & Grounding** | Static prompt; Claude + Ollama; no post-generation check; guardrails only on `/bob` | Structured JSON output (`answer`, `citations[]`, `confidence`, `used_chunks`); post-generation faithfulness verifier + UI verification badge; OWASP LLM Top 10 guardrails across all routes; multi-provider router + fallback (Anthropic/Gemini/OpenAI/Ollama/Watsonx) | Phase 4 |
| **Adaptive & Token Opt** | Single response format; exact-match Redis cache only; no token budgeter | Intent + user style detector (concise/detailed/beginner/expert, table/steps/bullets); context budget manager, chunk dedup/compression, rolling chat summary, semantic + exact cache, small-model routing, SSE streaming + dev stats panel | Phase 5 |
| **Backend API** | `/query`, `/ingest/file`, `/orchestrate/*`, `/bob/*`; in-memory rate limit | `/chat` (SSE), `/ingest`, `/documents`, `/feedback`, `/health`, `/metrics`; SQLite/Postgres conversation & feedback storage; per-user document isolation; request/trace IDs | Phase 6 |
| **Frontend UI/UX** | None | React + TypeScript + Vite + Tailwind ChatGPT/Claude-style UI; warm neutral + muted accent palette (no neon); minimalism + glassmorphism overlays + empty-state maximalism; Web Audio API ASMR sounds (mute + volume, off for reduced-motion); WCAG AA + component tests | Phase 7 |
| **Testing & Eval** | 29 unit/API tests; basic LLM judge | Full unit + integration + Playwright E2E + Locust/k6 load + security + accessibility tests; `>= 50` Q&A golden dataset (with unanswerable cases) evaluated via RAGAS/DeepEval with before/after CI gate | Phase 8 |
| **Deployment & Docs** | Basic Dockerfile + compose | Production Docker images, deployment guide, backup/monitoring runbooks, ADRs, API reference, CHANGELOG, release `v1.0.0` | Phase 9 |

---

## 2. Phase-by-Phase Execution Plan

- **Phase 1 — Architecture & Code Standards:** Initialize git & `origin` remote; restructure into clean layered packages (`src/api`, `src/core`, `src/ingestion`, `src/retrieval`, `src/generation`, `src/guardrails`, `src/evaluation`, `src/ibm`, `frontend/`, `tests/`, `docs/`, `scripts/`); add `pyproject.toml` (`ruff`, `black`, `mypy`), `.pre-commit-config.yaml`, `Makefile`, GitHub Actions CI (with `>= 80%` coverage gate), request-ID logging middleware, and updated `README.md` with Mermaid architecture diagram.
- **Phase 2 — Ingestion Pipeline:** Add file size/MIME validation, OCR fallback (`pypdf` + optional `pytesseract`/`pdf2image` graceful fallback), content-hash deduplication on re-ingest, structure-aware Markdown/heading/table chunking, parent-child chunking, and a `BaseVectorStore` interface (persistent Qdrant/Chroma/FAISS).
- **Phase 3 — Retrieval for High Accuracy:** Add toggleable query rewriting (using conversation history), multi-query / HyDE, metadata filtering, configurable reranker (`BAAI/bge-reranker-base` / `ms-marco-MiniLM`), and strict relevance-threshold abstention (`"not enough evidence"`).
- **Phase 4 — Generation & Hallucination Control:** Add structured JSON output (`answer`, `citations[]`, `confidence`, `used_chunks`), post-generation claim-vs-context faithfulness verifier (NLI / LLM-as-judge) producing `Verified` / `Partially verified` / `Not enough evidence` badges, OWASP LLM Top 10 input/context/output guardrails on all endpoints, and multi-provider routing with automatic fallback.
- **Phase 5 — Adaptive Answers & Token Optimization:** Add intent + style detection with per-user/session memory, `TokenBudgetManager` (dedupe overlapping chunks, trim/compress to budget), rolling conversation summary, semantic embedding cache + exact Redis cache, small-model query routing/rewriting, and SSE token streaming + latency/token dev stats.
- **Phase 6 — Backend API:** Implement `/chat` (SSE), `/ingest`, `/documents`, `/feedback`, `/health`, `/metrics`, SQLite/Postgres conversation & feedback persistence, per-user namespace isolation, Redis-backed rate limiting (with in-memory fallback), and OpenTelemetry-compatible trace IDs.
- **Phase 7 — Frontend UI/UX:** Build React + TypeScript + Vite + Tailwind app in `frontend/` matching ChatGPT/Claude layout, design tokens (light/dark, warm neutrals, zero neon), glassmorphism overlays, Web Audio API ASMR sounds (off by default for reduced-motion), collapsible Sources panel, verification badge, and Vitest/RTL component tests.
- **Phase 8 — Testing & RAG Evaluation:** Build `>= 50` Q&A golden dataset (including unanswerable questions), measure baseline & post-upgrade RAGAS/DeepEval metrics (faithfulness, answer relevancy, context precision/recall, MRR, refusal accuracy), plus Playwright E2E, Locust/k6 load tests, security/prompt-injection suite, and axe accessibility checks.
- **Phase 9 — Deployment & Docs:** Finalize production Dockerfiles, deployment guide, backup/recovery runbook, ADRs, API reference, before/after evaluation report, `CHANGELOG.md`, and tag `v1.0.0`.
