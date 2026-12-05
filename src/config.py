"""
Central configuration for the RAG system.
All tunables live here and are overridable via environment variables or a .env file.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Paths ---
    base_dir: Path = Path(__file__).resolve().parent.parent
    raw_data_dir: Path = base_dir / "data" / "raw"
    processed_data_dir: Path = base_dir / "data" / "processed"
    vector_index_dir: Path = base_dir / "data" / "vector_index"

    # --- LLM provider selection ---
    # "anthropic" | "ollama" | "openai" | "gemini"
    llm_provider: str = "anthropic"
    llm_fallback_provider: str = ""  # optional fallback provider if primary fails
    enable_structured_output: bool = True

    # --- Guardrails & Faithfulness Verification (Phase 4) ---
    enable_guardrails: bool = True
    enable_faithfulness_verifier: bool = True
    drop_unsupported_claims: bool = False
    faithfulness_min_threshold: float = 0.5

    # --- Anthropic (only used if llm_provider == "anthropic") ---
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-4-6"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.2
    llm_max_retries: int = 3

    # --- Ollama (free local LLM, only used if llm_provider == "ollama") ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_timeout_seconds: int = 120

    # --- Embeddings ---
    embedding_model_name: str = "sentence-transformers/all-mpnet-base-v2"
    embedding_batch_size: int = 64
    embedding_dim: int = 768  # must match embedding_model_name's output dim

    # --- Ingestion & Chunking ---
    max_file_size_mb: int = 25
    enable_ocr_fallback: bool = True
    min_extraction_confidence: float = 0.75
    chunk_size: int = 600  # child chunk characters (precise retrieval)
    chunk_overlap: int = 120  # characters
    parent_chunk_size: int = 1600  # parent chunk characters (complete context)
    enable_parent_child_chunking: bool = True
    min_chunk_size: int = 50

    # --- Vector Store ---
    vector_store_backend: str = "faiss"  # "faiss" | "qdrant" | "chroma"
    qdrant_url: str = ""
    qdrant_api_key: str = ""

    # --- Retrieval ---
    top_k_vector: int = 20  # candidates from vector search
    top_k_bm25: int = 20  # candidates from keyword search
    top_k_final: int = 5  # final chunks passed to LLM after rerank
    hybrid_alpha: float = 0.5  # weight: alpha*vector_score + (1-alpha)*bm25_score
    fusion_method: str = "rrf"  # "rrf" (Reciprocal Rank Fusion) or "weighted"
    rrf_k: int = 60  # RRF smoothing constant
    min_relevance_score: float = -2.0  # cross-encoder/fusion cutoff to filter noise
    abstain_on_low_relevance: bool = True
    expand_parent_context: bool = True
    enable_query_rewrite: bool = True
    enable_multi_query: bool = False
    enable_hyde: bool = False
    multi_query_count: int = 3
    rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = True

    # --- Adaptive Answers & Token Optimization (Phase 5) ---
    context_token_budget: int = 2400
    history_recent_turns: int = 4
    default_answer_style: str = "auto"

    # --- Caching ---
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600
    enable_cache: bool = True
    enable_semantic_cache: bool = True
    semantic_cache_threshold: float = 0.92

    # --- API & Auth ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_key: str = "change-me-in-production"  # simple bearer token for API auth
    # "api_key" | "ibm_iam" | "hybrid" (accepts either static API_KEY or IBM IAM JWT)
    auth_mode: str = "hybrid"
    rate_limit_per_minute: int = 60
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    enforce_user_isolation: bool = False
    database_path: Path = base_dir / "data" / "enterprise_rag.db"

    # --- IBM Cloud IAM ---
    ibm_cloud_api_key: str = ""
    ibm_iam_url: str = "https://iam.cloud.ibm.com/identity/token"
    ibm_iam_jwks_url: str = "https://iam.cloud.ibm.com/identity/keys"
    ibm_iam_issuer: str = "https://iam.cloud.ibm.com/identity"
    ibm_iam_verify_ssl: bool = True
    ibm_iam_token_refresh_buffer_seconds: int = 120
    ibm_iam_allowed_accounts: str = ""  # comma-separated IBM Cloud account IDs (empty = any)
    ibm_iam_required_scope: str = ""  # optional scope required in JWT

    # --- IBM Watson Orchestrate (watsonx Orchestrate) ---
    ibm_orchestrate_enabled: bool = True
    ibm_orchestrate_base_url: str = (
        ""  # e.g. https://api.us-south.watson-orchestrate.cloud.ibm.com/instances/<id>
    )
    ibm_orchestrate_agent_id: str = ""
    ibm_orchestrate_api_version: str = "2024-05-01"
    ibm_orchestrate_timeout_seconds: int = 60
    ibm_orchestrate_skill_name: str = "enterprise_rag_knowledge_skill"

    # --- IBM Bob (Agentic SDLC & Modernization Assistant) ---
    ibm_bob_enabled: bool = True
    ibm_bob_base_url: str = ""  # optional remote IBM Bob / MCP gateway URL
    ibm_bob_api_key: str = ""  # falls back to ibm_cloud_api_key if empty
    ibm_bob_default_mode: str = "ask"  # "ask" | "plan" | "agent"
    ibm_bob_security_scan: bool = True  # scan prompts/outputs for secrets & risky patterns
    ibm_bob_timeout_seconds: int = 60

    # --- Logging / monitoring ---
    log_level: str = "INFO"
    enable_metrics: bool = True

    # --- Multi-tenancy ---
    default_namespace: str = "default"


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton — avoids re-parsing env on every call."""
    settings = Settings()
    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_data_dir.mkdir(parents=True, exist_ok=True)
    settings.vector_index_dir.mkdir(parents=True, exist_ok=True)
    return settings
