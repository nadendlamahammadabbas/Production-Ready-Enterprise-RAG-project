# API Reference

All protected endpoints require `Authorization: Bearer <API_KEY or IBM_IAM_JWT>`.

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Service status & IBM integration flags |
| `GET` | `/health/live` | Public | Kubernetes liveness probe |
| `GET` | `/health/ready` | Public | Readiness probe + vector index count |
| `GET` | `/metrics` | Public | Prometheus metrics scrape endpoint |
| `POST` | `/query` | Bearer | Grounded RAG Q&A with verification badge, citations, and token stats |
| `POST` | `/chat` | Bearer | SSE streaming chat (`metadata`, `token`, `done` events) with SQLite persistence |
| `GET` | `/conversations` | Bearer | List/search user conversations (`?q=...`) |
| `GET` | `/conversations/{id}` | Bearer | Get messages for a conversation |
| `DELETE` | `/conversations/{id}` | Bearer | Delete a conversation |
| `POST` | `/ingest` / `/ingest/file` | Bearer | Upload & index PDF, DOCX, TXT, MD, or HTML (with OCR fallback & dedupe) |
| `GET` | `/documents` | Bearer | List indexed documents in namespace |
| `DELETE` | `/documents/{doc_id}` | Bearer | Delete document chunks and invalidate caches |
| `POST` | `/feedback` | Bearer | Submit thumbs-up (`1`) / thumbs-down (`-1`) feedback |
| `GET` | `/feedback/summary` | Bearer | Aggregate feedback counts |
| `GET` | `/iam/whoami` | Bearer | Inspect authenticated caller identity (API key or IBM IAM claims) |
| `GET` | `/orchestrate/skills/openapi.json` | Public | OpenAPI 3.0.3 skill spec for IBM watsonx Orchestrate |
| `POST` | `/orchestrate/query` | Bearer | Watsonx Orchestrate skill endpoint for grounded Q&A |
| `POST` | `/orchestrate/ingest` | Bearer | Watsonx Orchestrate skill endpoint for text ingestion |
| `POST` | `/orchestrate/delegate` | Bearer | Invoke outbound watsonx Orchestrate agent with RAG context |
| `GET` | `/bob/mcp/tools` | Public | MCP-compatible tool descriptors for IBM Bob |
| `POST` | `/bob/assist` | Bearer | Invoke IBM Bob (`ask` / `plan` / `agent`) with security scanning |
