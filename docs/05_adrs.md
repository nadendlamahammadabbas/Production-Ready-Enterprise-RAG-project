# Architecture Decision Records (ADRs)

## ADR-001: Hybrid FAISS + BM25 + Reciprocal Rank Fusion (RRF)
- **Decision:** Combine dense vector search (`FAISS IndexFlatIP`) with lexical `BM25Okapi`, fused via RRF (`rrf_k=60`) and reranked with a cross-encoder.
- **Rationale:** Pure vector search misses exact enterprise identifiers (product codes, error codes, IAM URLs), while pure BM25 misses paraphrases. RRF eliminates score-scale sensitivity between retrievers.

## ADR-002: Safe JSON Index Metadata Persistence (Replacing Pickle)
- **Decision:** Persist FAISS chunk metadata in `metadata.json` while keeping read-only fallback for legacy `metadata.pkl`.
- **Rationale:** Python `pickle` poses arbitrary code execution risks on untrusted files and breaks across dataclass refactors.

## ADR-003: Dual-Mode Auth (API Key + IBM Cloud IAM JWKS)
- **Decision:** Support `api_key`, `ibm_iam` (RS256 JWT via `iam.cloud.ibm.com/identity/keys`), and `hybrid` auth modes.
- **Rationale:** Enables zero-friction local development while enforcing enterprise IBM Cloud IAM account/scope governance in production.

## ADR-004: Bidirectional IBM watsonx Orchestrate & IBM Bob Integration
- **Decision:** Expose an OpenAPI 3.0.3 skill spec (`/orchestrate/skills/openapi.json`) + outbound agent runner, alongside IBM Bob Ask/Plan/Agent modes and MCP tool descriptors.
- **Rationale:** Allows the RAG engine to operate both as a governed knowledge skill inside watsonx Orchestrate and as an SDLC/modernization assistant for IBM Bob.

## ADR-005: Three-Stage Anti-Hallucination Pipeline
- **Decision:** Combine strict relevance-threshold abstention, structured JSON output (`answer`, `citations`, `confidence`, `used_chunks`), and post-generation `FaithfulnessVerifier`.
- **Rationale:** Prevents forced answers on unanswerable queries and surfaces explicit `Verified` / `Partially verified` / `Not enough evidence` trust badges.

## ADR-006: Two-Tier Caching + Token Budgeter
- **Decision:** Pair Redis exact-match caching with cosine-similarity `SemanticCache`, `TokenBudgetManager`, and rolling chat-history compression.
- **Rationale:** Cuts repeated LLM token spend and latency while keeping context within model budgets.
