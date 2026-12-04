"""
FastAPI router for IBM integrations:
  - IBM IAM identity inspection (`/iam/whoami`)
  - IBM watsonx Orchestrate custom skill endpoints & OpenAPI 3.0.3 spec (`/orchestrate/*`)
  - IBM Bob Ask/Plan/Agent assistant & MCP tool descriptors (`/bob/*`)
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.dependencies import get_pipeline
from src.api.schemas import (
    BobAssistRequest,
    BobAssistResponse,
    IngestResponse,
    OrchestrateDelegateRequest,
    OrchestrateIngestRequest,
    OrchestrateQueryRequest,
    OrchestrateQueryResponse,
)
from src.api.security import enforce_rate_limit, verify_api_key
from src.config import get_settings
from src.ibm.iam_client import CallerIdentity
from src.ibm.ibm_bob import IBMBobClient, get_bob_mcp_tools
from src.ibm.watson_orchestrate import (
    WatsonOrchestrateClient,
    build_orchestrate_openapi_spec,
)
from src.monitoring.metrics import WATSON_ORCHESTRATE_CALLS

router = APIRouter(tags=["IBM Integrations"])


@router.get("/iam/whoami")
async def iam_whoami(identity: CallerIdentity = Depends(verify_api_key)):
    """Return the authenticated caller identity (API key or IBM Cloud IAM JWT claims)."""
    return {
        "subject": identity.subject,
        "auth_type": identity.auth_type,
        "iam_id": identity.iam_id,
        "account_id": identity.account_id,
        "scopes": list(identity.scopes),
    }


# ---------------- IBM watsonx Orchestrate ----------------


@router.get("/orchestrate/skills/openapi.json")
async def orchestrate_openapi_spec(request: Request):
    """OpenAPI 3.0.3 skill spec for importing Enterprise RAG into IBM watsonx Orchestrate."""
    settings = get_settings()
    base_url = str(request.base_url).rstrip("/")
    return build_orchestrate_openapi_spec(
        server_url=base_url,
        skill_name=settings.ibm_orchestrate_skill_name,
    )


@router.post(
    "/orchestrate/query",
    response_model=OrchestrateQueryResponse,
    dependencies=[Depends(verify_api_key)],
)
async def orchestrate_query(
    req: OrchestrateQueryRequest,
    _rl=Depends(enforce_rate_limit),
):
    """Watsonx Orchestrate custom skill endpoint for grounded RAG Q&A."""
    settings = get_settings()
    if not settings.ibm_orchestrate_enabled:
        raise HTTPException(
            status_code=503, detail="IBM Watson Orchestrate integration is disabled."
        )

    pipeline = get_pipeline(req.namespace)
    result = pipeline.query(req.question, top_k=req.top_k, use_cache=True)
    citations = [
        f"[Source {s['index']}] {s['filename']} (score={s['relevance_score']:.3f})"
        for s in result.get("sources", [])
    ]
    WATSON_ORCHESTRATE_CALLS.labels(direction="inbound", status="success").inc()
    return OrchestrateQueryResponse(
        answer=result["answer"],
        citations=citations,
        namespace=req.namespace,
        cached=result.get("cached", False),
    )


@router.post(
    "/orchestrate/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(verify_api_key)],
)
async def orchestrate_ingest(
    req: OrchestrateIngestRequest,
    _rl=Depends(enforce_rate_limit),
):
    """Watsonx Orchestrate custom skill endpoint for ingesting text knowledge."""
    settings = get_settings()
    if not settings.ibm_orchestrate_enabled:
        raise HTTPException(
            status_code=503, detail="IBM Watson Orchestrate integration is disabled."
        )

    pipeline = get_pipeline(req.namespace)
    result = pipeline.ingest_text(title=req.title, content=req.content)
    WATSON_ORCHESTRATE_CALLS.labels(direction="inbound", status="success").inc()
    return IngestResponse(**result)


@router.post(
    "/orchestrate/delegate",
    dependencies=[Depends(verify_api_key)],
)
async def orchestrate_delegate(
    req: OrchestrateDelegateRequest,
    _rl=Depends(enforce_rate_limit),
):
    """Delegate a task to an IBM watsonx Orchestrate agent, optionally enriched with RAG context."""
    settings = get_settings()
    if not settings.ibm_orchestrate_enabled:
        raise HTTPException(
            status_code=503, detail="IBM Watson Orchestrate integration is disabled."
        )

    context: dict = {}
    if req.include_rag_context:
        pipeline = get_pipeline(req.namespace)
        chunks = pipeline.retriever.retrieve(req.message)
        context["rag_sources"] = [
            {
                "filename": c.metadata.get("filename", "unknown"),
                "score": score,
                "text": c.text[:500],
            }
            for c, score in chunks
        ]

    client = WatsonOrchestrateClient()
    return client.run_agent(
        message=req.message,
        agent_id=req.agent_id,
        thread_id=req.thread_id,
        context=context or None,
    )


# ---------------- IBM Bob ----------------


@router.get("/bob/mcp/tools")
async def bob_mcp_tools():
    """Expose MCP-compatible tool schemas for IBM Bob IDE & Bob Shell."""
    return {"tools": get_bob_mcp_tools()}


@router.post(
    "/bob/assist",
    response_model=BobAssistResponse,
    dependencies=[Depends(verify_api_key)],
)
async def bob_assist(
    req: BobAssistRequest,
    _rl=Depends(enforce_rate_limit),
):
    """Invoke IBM Bob in Ask, Plan, or Agent mode with RAG grounding and security scanning."""
    settings = get_settings()
    if not settings.ibm_bob_enabled:
        raise HTTPException(status_code=503, detail="IBM Bob integration is disabled.")

    pipeline = get_pipeline(req.namespace)
    bob_client = IBMBobClient()
    result = bob_client.assist(
        prompt=req.prompt,
        mode=req.mode,
        rag_pipeline=pipeline,
        namespace=req.namespace,
        ecosystem=req.ecosystem,
        top_k=req.top_k,
    )
    return BobAssistResponse(**result)
