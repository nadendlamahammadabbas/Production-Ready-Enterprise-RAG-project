# Changelog

All notable changes to this project are documented in this file.

## [v1.0.0] - 2026-12-05

### Added
- **IBM Enterprise Integrations:** IBM Cloud IAM token exchange & JWKS RS256 verification (`/iam/whoami`), IBM watsonx Orchestrate OpenAPI 3.0.3 custom skill & agent delegation (`/orchestrate/*`), and IBM Bob Ask/Plan/Agent modes with `BobSecurityScanner` & MCP tools (`/bob/*`).
- **Ingestion Pipeline:** File size & magic-byte validation, scanned-PDF OCR fallback, structure-aware + parent-child chunking, safe JSON vector-store persistence (`BaseVectorStore`), content-hash deduplication, and incremental filename re-indexing.
- **High-Accuracy Retrieval:** Multi-query RRF fusion, follow-up history query rewriting, optional multi-query/HyDE, metadata filtering, parent-context expansion, and strict relevance-threshold abstention.
- **Generation & Guardrails:** OWASP LLM Top 10 `GuardrailEngine` (input, retrieved context, output), structured JSON output, `FaithfulnessVerifier` with UI trust badges, and `FallbackGenerator` provider routing.
- **Adaptive Answers & Token Optimization:** `AdaptiveAnswerPlanner` with per-session style memory, `TokenBudgetManager` (dedup + compression + rolling history summary), and embedding-similarity `SemanticCache`.
- **Backend API & Persistence:** SSE `/chat` streaming, `/conversations`, `/documents`, `/feedback`, SQLite WAL storage, per-user namespace isolation, restricted CORS, and `X-Request-ID` correlation middleware.
- **Frontend UI/UX:** React + TypeScript + Vite + Tailwind ChatGPT/Claude-style interface with warm neutral design tokens (light/dark), glassmorphic overlays, Web Audio API ASMR sounds (reduced-motion aware), collapsible Sources drawer, and Vitest component tests.
- **QA & Ops:** 55-question golden dataset + RAGAS-style CI quality gate (`docs/eval_report.json`), OWASP security tests, Playwright E2E spec, Locust load test, production Dockerfiles, backup script, ADRs, API reference, and deployment guide.
