"""
Production FastAPI service.

Run with:  uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.concurrency import run_in_threadpool

from src.api.dependencies import get_pipeline, get_storage, resolve_namespace
from src.api.domain_router import router as domain_router
from src.api.ibm_router import router as ibm_router
from src.api.schemas import (
    ChatRequest,
    DeleteResponse,
    DocumentSummary,
    FeedbackRequest,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from src.api.security import enforce_rate_limit, verify_api_key
from src.config import get_settings
from src.core.middleware import RequestIDMiddleware
from src.ibm.iam_client import CallerIdentity
from src.monitoring.logger import configure_logging, get_logger
from src.utils.exceptions import (
    AuthError,
    DocumentLoadError,
    GenerationError,
    IBMIntegrationError,
    RAGBaseException,
    RetrievalError,
)

configure_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("api_startup")
    get_pipeline(get_settings().default_namespace)
    get_storage()
    yield
    logger.info("api_shutdown")


app = FastAPI(
    title="Enterprise RAG API",
    description="Production RAG service: hybrid retrieval + reranking + grounded generation",
    version="1.0.0",
    lifespan=lifespan,
)

_settings = get_settings()
_allowed_origins = [o.strip() for o in _settings.cors_origins.split(",") if o.strip()]

app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins or ["http://localhost:5173"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)

app.include_router(ibm_router)
app.include_router(domain_router)


@app.exception_handler(RAGBaseException)
async def rag_exception_handler(request, exc: RAGBaseException):
    status_map = {
        AuthError: 401,
        DocumentLoadError: 400,
        RetrievalError: 502,
        GenerationError: 502,
        IBMIntegrationError: 502,
    }
    status_code = status_map.get(type(exc), 500)
    return Response(
        content=json.dumps({"error": type(exc).__name__, "detail": str(exc)}),
        status_code=status_code,
        media_type="application/json",
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    settings = get_settings()
    return HealthResponse(
        status="ok",
        version=app.version,
        ibm_iam_mode=settings.auth_mode,
        ibm_orchestrate_enabled=settings.ibm_orchestrate_enabled,
        ibm_bob_enabled=settings.ibm_bob_enabled,
    )


@app.get("/health/live")
async def health_live():
    return {"status": "alive"}


@app.get("/health/ready")
async def health_ready():
    settings = get_settings()
    pipeline = get_pipeline(settings.default_namespace)
    return {
        "status": "ready",
        "namespace": settings.default_namespace,
        "vector_count": pipeline.vector_store.size,
    }


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/query", response_model=QueryResponse)
async def query(
    req: QueryRequest,
    identity: CallerIdentity = Depends(verify_api_key),
    _rl=Depends(enforce_rate_limit),
):
    eff_ns = resolve_namespace(req.namespace, identity)
    pipeline = get_pipeline(eff_ns)
    result = await run_in_threadpool(
        pipeline.query,
        req.question,
        top_k=req.top_k,
        use_cache=req.use_cache,
        chat_history=req.chat_history,
        filters=req.filters,
        enable_multi_query=req.enable_multi_query,
        enable_hyde=req.enable_hyde,
        session_id=identity.subject,
        answer_style=req.answer_style,
    )
    return QueryResponse(**result)


@app.post("/chat")
async def chat_stream(
    req: ChatRequest,
    identity: CallerIdentity = Depends(verify_api_key),
    _rl=Depends(enforce_rate_limit),
):
    """SSE streaming chat endpoint with persistent conversation history."""
    eff_ns = resolve_namespace(req.namespace, identity)
    storage = get_storage()
    conv = storage.create_or_get_conversation(
        conversation_id=req.conversation_id,
        user_id=identity.subject,
        namespace=eff_ns,
        title=req.message[:60],
    )
    prior_msgs = storage.get_messages(conv["id"], identity.subject)
    chat_history = [{"role": m["role"], "content": m["content"]} for m in prior_msgs]
    storage.add_message(conv["id"], "user", req.message)

    pipeline = get_pipeline(eff_ns)

    async def event_generator():
        result = await run_in_threadpool(
            pipeline.query,
            req.message,
            top_k=req.top_k,
            use_cache=req.use_cache,
            chat_history=chat_history or None,
            filters=req.filters,
            enable_multi_query=req.enable_multi_query,
            enable_hyde=req.enable_hyde,
            session_id=conv["id"],
            answer_style=req.answer_style,
        )

        meta_payload = {
            "conversation_id": conv["id"],
            "intent": result.get("intent", "quick_fact"),
            "style": result.get("style", "auto"),
            "cache_type": result.get("cache_type", "none"),
        }
        yield f"event: metadata\ndata: {json.dumps(meta_payload)}\n\n"

        answer_text = result.get("answer", "")
        words = answer_text.split(" ")
        for idx, word in enumerate(words):
            chunk = word if idx == len(words) - 1 else word + " "
            yield f"event: token\ndata: {json.dumps({'text': chunk})}\n\n"
            await asyncio.sleep(0)

        assistant_msg = storage.add_message(
            conv["id"],
            "assistant",
            answer_text,
            metadata={
                "sources": result.get("sources", []),
                "verification_badge": result.get("verification_badge", "Verified"),
                "faithfulness_score": result.get("faithfulness_score", 1.0),
            },
        )

        done_payload = {
            "conversation_id": conv["id"],
            "message_id": assistant_msg["id"],
            "sources": result.get("sources", []),
            "citations": result.get("citations", []),
            "verification_badge": result.get("verification_badge", "Verified"),
            "faithfulness_score": result.get("faithfulness_score", 1.0),
            "unsupported_claims": result.get("unsupported_claims", []),
            "guardrail_blocked": result.get("guardrail_blocked", False),
            "token_stats": result.get("token_stats", {}),
            "usage": result.get("usage", {}),
            "latency_ms": result.get("latency_ms", 0.0),
            "cached": result.get("cached", False),
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/conversations")
async def list_conversations(
    q: str | None = None,
    identity: CallerIdentity = Depends(verify_api_key),
):
    return {"conversations": get_storage().list_conversations(identity.subject, search_query=q)}


@app.get("/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: str,
    identity: CallerIdentity = Depends(verify_api_key),
):
    messages = get_storage().get_messages(conversation_id, identity.subject)
    return {"conversation_id": conversation_id, "messages": messages}


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    identity: CallerIdentity = Depends(verify_api_key),
):
    deleted = get_storage().delete_conversation(conversation_id, identity.subject)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": True, "conversation_id": conversation_id}


async def _handle_ingest_upload(file: UploadFile, namespace: str) -> IngestResponse:
    pipeline = get_pipeline(namespace)
    suffix = Path(file.filename or "upload.txt").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        result = await run_in_threadpool(
            pipeline.ingest_file, tmp_path, original_filename=file.filename
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return IngestResponse(**result)


@app.post("/ingest", response_model=IngestResponse)
@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    namespace: str = Form(default="default"),
    identity: CallerIdentity = Depends(verify_api_key),
    _rl=Depends(enforce_rate_limit),
):
    eff_ns = resolve_namespace(namespace, identity)
    return await _handle_ingest_upload(file, eff_ns)


@app.get("/documents")
async def list_documents(
    namespace: str = "default",
    identity: CallerIdentity = Depends(verify_api_key),
):
    eff_ns = resolve_namespace(namespace, identity)
    pipeline = get_pipeline(eff_ns)
    docs_map: dict[str, DocumentSummary] = {}
    for chunk in pipeline.vector_store.all_chunks():
        if chunk.doc_id not in docs_map:
            docs_map[chunk.doc_id] = DocumentSummary(
                doc_id=chunk.doc_id,
                filename=str(chunk.metadata.get("filename", "unknown")),
                file_type=str(chunk.metadata.get("file_type", "unknown")),
                chunk_count=0,
                ingested_at=str(chunk.metadata.get("ingested_at", "")),
            )
        docs_map[chunk.doc_id].chunk_count += 1
    return {"namespace": eff_ns, "documents": [d.model_dump() for d in docs_map.values()]}


@app.delete("/documents/{doc_id}", response_model=DeleteResponse)
async def delete_document(
    doc_id: str,
    namespace: str = "default",
    identity: CallerIdentity = Depends(verify_api_key),
    _rl=Depends(enforce_rate_limit),
):
    eff_ns = resolve_namespace(namespace, identity)
    pipeline = get_pipeline(eff_ns)
    result = await run_in_threadpool(pipeline.delete_document, doc_id)
    if result["chunks_removed"] == 0:
        raise HTTPException(status_code=404, detail=f"No chunks found for doc_id={doc_id}")
    return DeleteResponse(**result)


@app.post("/feedback")
async def submit_feedback(
    req: FeedbackRequest,
    identity: CallerIdentity = Depends(verify_api_key),
):
    saved = get_storage().add_feedback(
        conversation_id=req.conversation_id,
        message_id=req.message_id,
        user_id=identity.subject,
        rating=req.rating,
        comment=req.comment,
    )
    return saved


@app.get("/feedback/summary")
async def feedback_summary(identity: CallerIdentity = Depends(verify_api_key)):
    return get_storage().get_feedback_summary()


@app.get("/namespaces/{namespace}/stats")
async def namespace_stats(
    namespace: str,
    identity: CallerIdentity = Depends(verify_api_key),
):
    eff_ns = resolve_namespace(namespace, identity)
    pipeline = get_pipeline(eff_ns)
    return {
        "namespace": eff_ns,
        "vector_count": pipeline.vector_store.size,
        "bm25_corpus_size": len(pipeline.bm25_index.chunks),
    }
