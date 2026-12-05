from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    namespace: str = Field(default="default")
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_cache: bool = Field(default=True)
    filters: dict[str, Any] | None = Field(default=None)
    chat_history: list[dict[str, str]] | None = Field(default=None)
    enable_multi_query: bool | None = Field(default=None)
    enable_hyde: bool | None = Field(default=None)
    session_id: str | None = Field(default=None)
    answer_style: Literal["auto", "concise", "detailed", "beginner", "expert"] | None = Field(
        default=None
    )


class SourceRef(BaseModel):
    index: int
    filename: str
    doc_id: str
    chunk_id: str
    relevance_score: float
    text_preview: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceRef] = []
    citations: list[str] = []
    confidence: float = 1.0
    used_chunks: list[int] = []
    verification_badge: str = "Verified"
    faithfulness_score: float = 1.0
    unsupported_claims: list[str] = []
    guardrail_blocked: bool = False
    intent: str = "quick_fact"
    style: str = "auto"
    cache_type: str = "none"
    latency_ms: float = 0.0
    token_stats: dict = {}
    usage: dict = {}
    cached: bool = False


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_indexed: int
    skipped_duplicates: int = 0


class DeleteResponse(BaseModel):
    chunks_removed: int


class HealthResponse(BaseModel):
    status: str
    version: str
    ibm_iam_mode: str = "hybrid"
    ibm_orchestrate_enabled: bool = True
    ibm_bob_enabled: bool = True


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None)
    namespace: str = Field(default="default")
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_cache: bool = Field(default=True)
    filters: dict[str, Any] | None = Field(default=None)
    enable_multi_query: bool | None = Field(default=None)
    enable_hyde: bool | None = Field(default=None)
    answer_style: Literal["auto", "concise", "detailed", "beginner", "expert"] | None = Field(
        default=None
    )


class FeedbackRequest(BaseModel):
    conversation_id: str = Field(..., min_length=1)
    message_id: str = Field(..., min_length=1)
    rating: Literal[-1, 1]
    comment: str = Field(default="", max_length=1000)


class DocumentSummary(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    chunk_count: int
    ingested_at: str = ""


# ---------------- IBM Watson Orchestrate ----------------


class OrchestrateQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    namespace: str = Field(default="default")
    top_k: int | None = Field(default=None, ge=1, le=20)


class OrchestrateQueryResponse(BaseModel):
    answer: str
    citations: list[str] = []
    namespace: str
    cached: bool = False


class OrchestrateIngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=1)
    namespace: str = Field(default="default")


class OrchestrateDelegateRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    agent_id: str | None = None
    thread_id: str | None = None
    namespace: str = Field(default="default")
    include_rag_context: bool = Field(default=True)


# ---------------- IBM Bob ----------------


class BobAssistRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    mode: Literal["ask", "plan", "agent"] = Field(default="ask")
    namespace: str = Field(default="default")
    ecosystem: str | None = Field(default=None, description="e.g. java, python, zos, ibmi")
    top_k: int | None = Field(default=None, ge=1, le=20)


class BobAssistResponse(BaseModel):
    mode: str
    answer: str
    sources: list[SourceRef] = []
    usage: dict = {}
    backend: str
    security_scan: dict = {}
