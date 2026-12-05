# Enterprise Knowledge Base — Operations, Security & IBM Cloud Guide

## 1. Refund & Billing Policy
Customers on Standard and Enterprise annual plans may request a full refund within 30 calendar days of initial purchase by emailing billing@enterprise-rag.example. Monthly plans are eligible for a 14-day refund window. Pro-rata refunds after 30 days require VP of Finance approval (code FIN-APR-204). Invoices are issued on the 1st of each month with Net-30 payment terms.

## 2. Service Level Agreement (SLA) & Uptime
The Enterprise RAG API guarantees 99.95% monthly uptime for production namespaces. Planned maintenance occurs Sundays between 02:00 and 04:00 UTC with 72 hours advance notice. P1 critical incidents have a 15-minute initial response target and a 4-hour resolution target. P2 high-severity incidents have a 1-hour response target.

## 3. IBM Cloud IAM Authentication
All service-to-service calls to IBM Cloud use OAuth2 API-key-to-Bearer token exchange against `https://iam.cloud.ibm.com/identity/token` with grant type `urn:ibm:params:oauth:grant-type:apikey`. Tokens are cached in memory and refreshed 120 seconds before expiration. Inbound JWT tokens are verified via RS256 against `https://iam.cloud.ibm.com/identity/keys` with optional account allowlists (`IBM_IAM_ALLOWED_ACCOUNTS`) and scope checks (`IBM_IAM_REQUIRED_SCOPE`).

## 4. IBM watsonx Orchestrate Integration
The Enterprise RAG service exposes an OpenAPI 3.0.3 custom skill specification at `/orchestrate/skills/openapi.json` annotated with `x-ibm-skill-name`. Orchestrate skills call `/orchestrate/query` for grounded Q&A and `/orchestrate/ingest` for text ingestion. Outbound agent delegation uses `/orchestrate/delegate` targeting `/v1/orchestrate/runs` with automatic 401 token refresh.

## 5. IBM Bob Assistant & Security Guardrails
IBM Bob operates in three modes: `ask` for contextual Q&A, `plan` for structured engineering or modernization plans, and `agent` for autonomous tool execution. Before any prompt or response is returned, `BobSecurityScanner` and `GuardrailEngine` scan for leaked AWS keys (`AKIA...`), Anthropic keys (`sk-ant-...`), private keys, PII (emails, SSNs), and destructive SQL or shell commands (`DROP TABLE`, `rm -rf /`).

## 6. Retrieval & Chunking Architecture
Documents (PDF, DOCX, TXT, MD, HTML) undergo magic-byte validation (`%PDF-` for PDFs, `PK\x03\x04` for DOCX) and a 25 MB size cap. Scanned PDFs fall back to Tesseract OCR. Structure-aware parent-child chunking creates 1600-character parent blocks and 600-character child chunks with 120-character overlap. Retrieval fuses dense FAISS `IndexFlatIP` vectors (`all-mpnet-base-v2`, 768 dimensions) and BM25 keyword scores using Reciprocal Rank Fusion (`rrf_k=60`), followed by cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) and strict abstention below `min_relevance_score`.

## 7. Caching & Token Optimization
Two-tier caching combines an exact-match Redis cache (`rag:cache:{namespace}:{sha256}`) with an in-memory cosine-similarity semantic cache (threshold 0.92, max 256 entries per namespace). Both caches invalidate automatically on document ingestion or deletion. `TokenBudgetManager` enforces a 2400-token context budget, deduplicates chunks above 0.85 Jaccard similarity, and compresses chat history beyond the 4 most recent turns.

## 8. Disaster Recovery & Backups
FAISS vector indexes (`index.faiss` and `metadata.json`), BM25 indexes (`bm25.pkl`), and SQLite conversation databases (`enterprise_rag.db`) are backed up daily at 01:00 UTC to encrypted object storage with 30-day retention. Recovery Point Objective (RPO) is 24 hours and Recovery Time Objective (RTO) is 2 hours.
