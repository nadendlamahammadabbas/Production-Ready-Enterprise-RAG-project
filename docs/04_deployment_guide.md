# Deployment & Operations Guide

## 1. Docker Compose (Full Stack)

```bash
cp .env.example .env
# Edit .env with API_KEY, ANTHROPIC_API_KEY (or LLM_PROVIDER=ollama), and optional IBM_* keys
docker compose -f docker/docker-compose.yml up --build -d
```

- **Frontend UI:** `http://localhost:3000` (Nginx proxies `/api/*` to `rag-api:8000` with SSE buffering disabled).
- **Backend API:** `http://localhost:8000` (Swagger UI at `/docs`, Prometheus metrics at `/metrics`).
- **Smoke Test:** `python scripts/smoke_test.py`

## 2. Cloud Deployment (Cloud Run / Railway / Render)

1. Build and push `docker/Dockerfile` (backend) and `docker/Dockerfile.frontend` (frontend, setting `VITE_API_BASE_URL` or Nginx proxy).
2. Configure environment variables from `.env.example`:
   - Set `AUTH_MODE=ibm_iam` (or `hybrid`) and `IBM_IAM_ALLOWED_ACCOUNTS` for IBM Cloud IAM JWT enforcement.
   - Set `CORS_ORIGINS` to your exact frontend domain(s).
   - Mount persistent storage at `/app/data` for FAISS indexes and `enterprise_rag.db` (or swap to Qdrant + PostgreSQL for multi-replica scaling).
3. Configure readiness/liveness probes:
   - Liveness: `GET /health/live`
   - Readiness: `GET /health/ready`

## 3. Backup & Restore

```bash
python scripts/backup_vectors.py --out ./backups
```

Creates a timestamped `.tar.gz` archive containing `data/vector_index/` and `data/enterprise_rag.db`. To restore, extract into `/app/data/` and restart `rag-api`.

## 4. Monitoring & Logging

- **Structured Logs:** JSON logs via `structlog` with `X-Request-ID` correlation on every HTTP request.
- **Prometheus Metrics (`/metrics`):** `rag_queries_total`, `rag_query_latency_seconds`, `rag_retrieval_latency_seconds`, `rag_rerank_latency_seconds`, `rag_llm_latency_seconds`, `rag_cache_hits_total`, `rag_cache_misses_total`, `rag_guardrail_events_total`, `rag_verification_badges_total`, `rag_ibm_iam_*`, `rag_watson_orchestrate_*`, `rag_ibm_bob_*`.
