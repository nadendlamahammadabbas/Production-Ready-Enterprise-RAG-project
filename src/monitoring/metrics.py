"""
Prometheus metrics exposed at /metrics for scraping.
Tracks the numbers that actually matter operationally for a RAG service.
"""

from prometheus_client import Counter, Gauge, Histogram

# --- Request-level ---
QUERY_COUNT = Counter("rag_queries_total", "Total number of RAG queries", ["namespace", "status"])
QUERY_LATENCY = Histogram(
    "rag_query_latency_seconds",
    "End-to-end query latency",
    ["namespace"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30),
)

# --- Stage-level latency (helps find the bottleneck) ---
RETRIEVAL_LATENCY = Histogram("rag_retrieval_latency_seconds", "Retrieval stage latency")
RERANK_LATENCY = Histogram("rag_rerank_latency_seconds", "Reranking stage latency")
LLM_LATENCY = Histogram("rag_llm_latency_seconds", "LLM generation latency")
EMBEDDING_LATENCY = Histogram("rag_embedding_latency_seconds", "Embedding computation latency")

# --- Cache ---
CACHE_HITS = Counter("rag_cache_hits_total", "Cache hits")
CACHE_MISSES = Counter("rag_cache_misses_total", "Cache misses")

# --- Ingestion ---
DOCUMENTS_INGESTED = Counter("rag_documents_ingested_total", "Documents ingested", ["namespace"])
CHUNKS_INDEXED = Counter("rag_chunks_indexed_total", "Chunks indexed", ["namespace"])
INGESTION_ERRORS = Counter("rag_ingestion_errors_total", "Ingestion failures", ["reason"])

# --- Index health ---
INDEX_SIZE = Gauge(
    "rag_index_vector_count", "Number of vectors currently in the index", ["namespace"]
)

# --- LLM cost/usage tracking ---
LLM_TOKENS_USED = Counter(
    "rag_llm_tokens_total", "LLM tokens consumed", ["type"]
)  # type=input/output

# --- IBM Integrations (IAM, Watson Orchestrate, IBM Bob) ---
IBM_IAM_TOKEN_REQUESTS = Counter(
    "rag_ibm_iam_token_requests_total", "IBM IAM token exchange attempts", ["status"]
)
IBM_IAM_AUTH_VALIDATIONS = Counter(
    "rag_ibm_iam_auth_validations_total", "Inbound IBM IAM JWT validations", ["status"]
)
WATSON_ORCHESTRATE_CALLS = Counter(
    "rag_watson_orchestrate_calls_total", "Watson Orchestrate invocations", ["direction", "status"]
)
WATSON_ORCHESTRATE_LATENCY = Histogram(
    "rag_watson_orchestrate_latency_seconds", "Watson Orchestrate call latency"
)
IBM_BOB_REQUESTS = Counter(
    "rag_ibm_bob_requests_total", "IBM Bob assistant requests", ["mode", "status"]
)
IBM_BOB_SECURITY_FLAGS = Counter(
    "rag_ibm_bob_security_flags_total", "IBM Bob security/governance flags triggered", ["category"]
)
GUARDRAIL_EVENTS = Counter(
    "rag_guardrail_events_total", "OWASP LLM guardrail triggers", ["stage", "category"]
)
VERIFICATION_BADGES = Counter(
    "rag_verification_badges_total", "Post-generation verification badges", ["badge"]
)
AUDIT_FINDINGS_EMITTED = Counter(
    "rag_audit_findings_total",
    "Deterministic audit and logistics findings emitted",
    ["domain", "severity", "rule"],
)
