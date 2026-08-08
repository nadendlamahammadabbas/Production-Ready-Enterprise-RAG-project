# Enterprise RAG System

A production-grade Retrieval-Augmented Generation service: hybrid (vector + keyword)
retrieval, cross-encoder reranking, grounded generation via Claude, caching, auth,
rate limiting, observability, and an evaluation harness.

## Architecture

```
                        ┌─────────────────────────────────────────────┐
                        │                FastAPI Layer                │
                        │   /query  /ingest/file  /documents  /health │
                        │        auth (bearer) + rate limiting        │
                        └───────────────────┬───────────────────────-─┘
                                             │
                        ┌────────────────────▼────────────────────────┐
                        │              RAGPipeline (orchestrator)      │
                        └───┬──────────┬──────────┬──────────┬────────┘
                            │          │          │          │
              ┌─────────────▼──┐  ┌────▼─────┐ ┌──▼──────┐ ┌─▼──────────┐
              │ Ingestion       │  │ Hybrid   │ │ Redis   │ │ Claude     │
              │ Loader→Chunker  │  │ Retriever│ │ Cache   │ │ Generator  │
              │                 │  │ (vector +│ │         │ │            │
              │                 │  │ BM25 +   │ │         │ │            │
              │                 │  │ rerank)  │ │         │ │            │
              └────────┬────────┘  └────┬─────┘ └─────────┘ └────────────┘
                       │                │
              ┌────────▼────────┐  ┌────▼─────┐
              │ Embedder         │  │ FAISS +  │
              │ (sentence-       │  │ BM25     │
              │ transformers)    │  │ indexes  │
              └──────────────────┘  └──────────┘
```

**Retrieval flow**: query → embed → [FAISS vector search + BM25 keyword search in
parallel] → weighted score fusion → cross-encoder rerank → top-K chunks → prompt →
Claude → grounded answer with source citations.

## Why these design choices

- **Hybrid retrieval (vector + BM25)**: pure embeddings miss exact-match terms
  (product codes, error codes, names/acronyms) that show up constantly in enterprise
  docs. BM25 catches those; vectors catch semantic paraphrase. Fusing both beats
  either alone.
- **Cross-encoder rerank**: bi-encoder search is fast but approximate at scale;
  reranking the small candidate set with a cross-encoder meaningfully improves
  precision before the (expensive) LLM call.
- **FAISS Flat index**: exact search, not approximate — correct by default. Swap in
  `IndexIVFFlat`/`IndexHNSWFlat` once a namespace exceeds ~1M vectors (documented
  inline in `vector_store.py`).
- **Namespace isolation**: every index (vector + BM25) is scoped per namespace, so
  one deployment can serve multiple tenants/departments without data bleed.
- **Cache fails open**: if Redis is unreachable, the system falls back to live
  generation instead of erroring — availability over cache-hit-rate.
- **Grounding-first system prompt**: the model is explicitly told to refuse to
  answer, and to flag document conflicts, rather than to make things up — the
  single most important requirement for enterprise trust in RAG output.

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY, API_KEY (auth token for this service), etc.

# 3. Start Redis (for caching)
docker run -d -p 6379:6379 redis:7-alpine

# 4. Ingest documents
python scripts/ingest_cli.py --dir ./data/raw --namespace default

# 5. Run the API
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Or run the whole stack with Docker Compose:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export API_KEY=your-chosen-token
docker compose -f docker/docker-compose.yml up --build
```

## Usage

**Ingest a document:**
```bash
curl -X POST http://localhost:8000/ingest/file \
  -H "Authorization: Bearer your-chosen-token" \
  -F "file=@./report.pdf" \
  -F "namespace=default"
```

**Query:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer your-chosen-token" \
  -H "Content-Type: application/json" \
  -d '{"question": "What was Q3 revenue growth?", "namespace": "default"}'
```

Response:
```json
{
  "answer": "According to [Source 1], Q3 revenue grew 14% year over year...",
  "sources": [
    {"index": 1, "filename": "q3_report.pdf", "doc_id": "a1b2c3...", "relevance_score": 0.91, ...}
  ],
  "usage": {"input_tokens": 842, "output_tokens": 96},
  "cached": false
}
```

**Delete a document** (e.g. on re-upload or retraction):
```bash
curl -X DELETE "http://localhost:8000/documents/{doc_id}?namespace=default" \
  -H "Authorization: Bearer your-chosen-token"
```

**Health & metrics:**
```bash
curl http://localhost:8000/health
curl http://localhost:8000/metrics   # Prometheus format
```

## Evaluation

Create `eval_cases.json`:
```json
[
  {"question": "What is our refund policy?", "relevant_doc_ids": ["a1b2c3d4"]}
]
```

Run:
```bash
python scripts/run_eval.py --cases eval_cases.json --namespace default
```

This uses Claude as an LLM-judge to score **faithfulness** (is the answer grounded
in retrieved context?) and **answer relevance**, plus **retrieval precision** against
labeled gold documents if provided. Wire this into CI to catch regressions when you
change chunking, retrieval weights, or prompts.

## Testing

```bash
pytest tests/ -v
```

## Tuning knobs (all in `.env` / `src/config.py`)

| Setting | Effect |
|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Larger chunks = more context per chunk, fewer chunks needed; more overlap = less boundary information loss, more index size |
| `HYBRID_ALPHA` | 1.0 = pure vector search, 0.0 = pure keyword search |
| `TOP_K_VECTOR` / `TOP_K_BM25` | Candidate pool size before fusion — raise if recall is low |
| `TOP_K_FINAL` | How many chunks actually go into the LLM prompt — raise for complex multi-fact questions, lower for cost/latency |
| `USE_RERANKER` | Disable for lower latency at some precision cost |
| `CACHE_TTL_SECONDS` | Balance freshness vs. cost savings |

## Production hardening checklist (beyond what's implemented)

- [ ] Replace in-memory rate limiter with Redis-backed limiter for multi-instance deployments
- [ ] Add OAuth2/JWT or mTLS if not sitting behind a gateway that handles auth
- [ ] Move FAISS to `IndexIVFFlat` or a managed vector DB (Pinecone/Weaviate/pgvector) past ~1M vectors per namespace
- [ ] Add PII scrubbing/redaction at ingestion if source docs may contain sensitive data
- [ ] Add async task queue (Celery/RQ) for large document ingestion instead of blocking the request
- [ ] Add structured audit logging of who queried what, for compliance
- [ ] Set up alerting on the Prometheus metrics (latency p99, error rate, cache hit rate)

## Known limitations

- FAISS `IndexFlatIP` is exact but O(n) search — fine to a few hundred thousand
  vectors per namespace, not built for tens of millions.
- BM25 index rebuilds from the full corpus on every ingestion batch (no incremental
  update) — fine for periodic batch ingestion, not ideal for very high-frequency
  streaming ingestion.
- The in-memory rate limiter resets on restart and doesn't coordinate across
  multiple API instances — see hardening checklist.
