"""
Production FastAPI service.

Run with:  uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.dependencies import get_pipeline
from src.api.ibm_router import router as ibm_router
from src.api.schemas import (
    DeleteResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from src.api.security import enforce_rate_limit, verify_api_key
from src.config import get_settings
from src.core.middleware import RequestIDMiddleware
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
    # Warm the default namespace pipeline so the first request isn't slow
    get_pipeline(get_settings().default_namespace)
    yield
    logger.info("api_shutdown")


app = FastAPI(
    title="Enterprise RAG API",
    description="Production RAG service: hybrid retrieval + reranking + grounded generation",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict to known origins in production
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(ibm_router)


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


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
async def query(req: QueryRequest, _rl=Depends(enforce_rate_limit)):
    pipeline = get_pipeline(req.namespace)
    result = pipeline.query(
        req.question,
        top_k=req.top_k,
        use_cache=req.use_cache,
        chat_history=req.chat_history,
        filters=req.filters,
        enable_multi_query=req.enable_multi_query,
        enable_hyde=req.enable_hyde,
        session_id=req.session_id,
        answer_style=req.answer_style,
    )
    return QueryResponse(**result)


@app.post("/ingest/file", response_model=IngestResponse, dependencies=[Depends(verify_api_key)])
async def ingest_file(
    file: UploadFile = File(...),
    namespace: str = Form(default="default"),
    _rl=Depends(enforce_rate_limit),
):
    pipeline = get_pipeline(namespace)
    suffix = Path(file.filename or "upload.txt").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        result = pipeline.ingest_file(tmp_path, original_filename=file.filename)
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return IngestResponse(**result)


@app.delete(
    "/documents/{doc_id}", response_model=DeleteResponse, dependencies=[Depends(verify_api_key)]
)
async def delete_document(doc_id: str, namespace: str = "default", _rl=Depends(enforce_rate_limit)):
    pipeline = get_pipeline(namespace)
    result = pipeline.delete_document(doc_id)
    if result["chunks_removed"] == 0:
        raise HTTPException(status_code=404, detail=f"No chunks found for doc_id={doc_id}")
    return DeleteResponse(**result)


@app.get("/namespaces/{namespace}/stats", dependencies=[Depends(verify_api_key)])
async def namespace_stats(namespace: str):
    pipeline = get_pipeline(namespace)
    return {
        "namespace": namespace,
        "vector_count": pipeline.vector_store.size,
        "bm25_corpus_size": len(pipeline.bm25_index.chunks),
    }
