"""
IBM watsonx Orchestrate integration.

Supports bidirectional integration:
1. Outbound (`WatsonOrchestrateClient`): invokes watsonx Orchestrate agents/skills
   authenticated via IBM Cloud IAM (`IBMIAMClient`), with automatic token refresh
   on 401 and exponential-backoff retries on transient failures.
2. Inbound (`build_orchestrate_openapi_spec`): generates a watsonx Orchestrate-ready
   OpenAPI 3.0.3 skill specification with IBM IAM OAuth2 / Bearer securitySchemes so
   this Enterprise RAG service can be imported directly into Orchestrate as a custom skill.
"""

from __future__ import annotations

import time
from typing import Any

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import get_settings
from src.ibm.iam_client import IBMIAMClient
from src.monitoring.logger import get_logger
from src.monitoring.metrics import WATSON_ORCHESTRATE_CALLS, WATSON_ORCHESTRATE_LATENCY
from src.utils.exceptions import IBMIntegrationError

logger = get_logger(__name__)


class WatsonOrchestrateClient:
    """Client for IBM watsonx Orchestrate Agent Runs & Skills APIs."""

    def __init__(
        self,
        base_url: str | None = None,
        agent_id: str | None = None,
        iam_client: IBMIAMClient | None = None,
        timeout_seconds: int | None = None,
    ):
        settings = get_settings()
        self.base_url = (
            base_url if base_url is not None else settings.ibm_orchestrate_base_url
        ).rstrip("/")
        self.agent_id = agent_id if agent_id is not None else settings.ibm_orchestrate_agent_id
        self.api_version = settings.ibm_orchestrate_api_version
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else settings.ibm_orchestrate_timeout_seconds
        )
        self.iam_client = iam_client or IBMIAMClient()

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.iam_client.is_configured)

    def _headers(self, force_refresh: bool = False) -> dict[str, str]:
        headers = self.iam_client.get_auth_headers(force_refresh=force_refresh)
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json"
        return headers

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
        retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
        reraise=True,
    )
    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        resp = requests.post(
            url,
            headers=self._headers(force_refresh=False),
            params={"version": self.api_version},
            json=payload,
            timeout=self.timeout_seconds,
        )
        if resp.status_code == 401:
            # Refresh IBM IAM token once and retry
            resp = requests.post(
                url,
                headers=self._headers(force_refresh=True),
                params={"version": self.api_version},
                json=payload,
                timeout=self.timeout_seconds,
            )
        resp.raise_for_status()
        return resp.json()

    def run_agent(
        self,
        message: str,
        agent_id: str | None = None,
        thread_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Invoke a watsonx Orchestrate agent run.

        Raises `IBMIntegrationError` if Orchestrate is not configured or the API fails.
        """
        if not self.is_configured:
            raise IBMIntegrationError(
                "IBM watsonx Orchestrate is not configured. "
                "Set IBM_ORCHESTRATE_BASE_URL and IBM_CLOUD_API_KEY."
            )

        target_agent = agent_id or self.agent_id
        if not target_agent:
            raise IBMIntegrationError("No Watson Orchestrate agent_id provided or configured.")

        payload: dict[str, Any] = {
            "agent_id": target_agent,
            "message": {"role": "user", "content": message},
        }
        if thread_id:
            payload["thread_id"] = thread_id
        if context:
            payload["context"] = context

        start = time.perf_counter()
        try:
            result = self._post("/v1/orchestrate/runs", payload)
            WATSON_ORCHESTRATE_CALLS.labels(direction="outbound", status="success").inc()
            return result
        except Exception as exc:
            WATSON_ORCHESTRATE_CALLS.labels(direction="outbound", status="error").inc()
            logger.error("watson_orchestrate_run_failed", agent_id=target_agent, error=str(exc))
            raise IBMIntegrationError(f"Watson Orchestrate run failed: {exc}") from exc
        finally:
            WATSON_ORCHESTRATE_LATENCY.observe(time.perf_counter() - start)

    def list_agents(self) -> list[dict[str, Any]]:
        """List available watsonx Orchestrate agents in the configured instance."""
        if not self.is_configured:
            raise IBMIntegrationError(
                "IBM watsonx Orchestrate is not configured. "
                "Set IBM_ORCHESTRATE_BASE_URL and IBM_CLOUD_API_KEY."
            )
        url = f"{self.base_url}/v1/orchestrate/agents"
        try:
            resp = requests.get(
                url,
                headers=self._headers(force_refresh=False),
                params={"version": self.api_version},
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("agents", data if isinstance(data, list) else [])
        except Exception as exc:
            logger.error("watson_orchestrate_list_agents_failed", error=str(exc))
            raise IBMIntegrationError(f"Failed to list Watson Orchestrate agents: {exc}") from exc


def build_orchestrate_openapi_spec(
    server_url: str = "http://localhost:8000",
    skill_name: str = "enterprise_rag_knowledge_skill",
) -> dict[str, Any]:
    """
    Build an OpenAPI 3.0.3 specification compatible with IBM watsonx Orchestrate
    custom skill import, using IBM Cloud IAM / Bearer securitySchemes.
    """
    settings = get_settings()
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "Enterprise RAG Knowledge Skill",
            "description": (
                "Hybrid vector + BM25 + cross-encoder RAG skill for IBM watsonx Orchestrate. "
                "Supports grounded Q&A with source citations and knowledge ingestion."
            ),
            "version": "1.0.0",
        },
        "servers": [{"url": server_url.rstrip("/")}],
        "x-ibm-skill-name": skill_name,
        "x-ibm-skill-subtype": "private",
        "security": [{"IBM_IAM_OAuth2": []}, {"BearerAuth": []}],
        "paths": {
            "/orchestrate/query": {
                "post": {
                    "operationId": "ask_enterprise_knowledge",
                    "summary": "Ask a grounded question against the Enterprise RAG knowledge base",
                    "x-ibm-nl-intent-examples": [
                        "Search enterprise documents for",
                        "What does our policy say about",
                        "Find information in the knowledge base about",
                    ],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["question"],
                                    "properties": {
                                        "question": {
                                            "type": "string",
                                            "description": "Natural language question to answer.",
                                        },
                                        "namespace": {
                                            "type": "string",
                                            "default": settings.default_namespace,
                                            "description": "Tenant/knowledge namespace.",
                                        },
                                        "top_k": {
                                            "type": "integer",
                                            "default": settings.top_k_final,
                                            "minimum": 1,
                                            "maximum": 20,
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Grounded answer with source citations",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "answer": {"type": "string"},
                                            "citations": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            },
                                            "namespace": {"type": "string"},
                                            "cached": {"type": "boolean"},
                                        },
                                    }
                                }
                            },
                        }
                    },
                }
            },
            "/orchestrate/ingest": {
                "post": {
                    "operationId": "ingest_enterprise_text",
                    "summary": "Ingest structured text content into the Enterprise RAG knowledge base",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["title", "content"],
                                    "properties": {
                                        "title": {"type": "string"},
                                        "content": {"type": "string"},
                                        "namespace": {
                                            "type": "string",
                                            "default": settings.default_namespace,
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Ingestion summary",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "documents_ingested": {"type": "integer"},
                                            "chunks_indexed": {"type": "integer"},
                                        },
                                    }
                                }
                            },
                        }
                    },
                }
            },
        },
        "components": {
            "securitySchemes": {
                "IBM_IAM_OAuth2": {
                    "type": "oauth2",
                    "flows": {
                        "clientCredentials": {
                            "tokenUrl": settings.ibm_iam_url,
                            "scopes": {},
                        }
                    },
                },
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "bearerFormat": "JWT",
                },
            }
        },
    }
