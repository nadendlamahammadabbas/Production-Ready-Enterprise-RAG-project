"""
IBM Bob (Agentic Enterprise SDLC & Modernization Assistant) integration.

Provides:
1. `BobSecurityScanner`: governance & security guardrail that detects and
   redacts leaked secrets/keys and flags risky patterns in prompts or outputs.
2. `IBMBobClient`: supports IBM Bob's three operational modes (`ask`, `plan`,
   `agent`), either delegating to a configured IBM Bob Enterprise/MCP gateway
   (authenticated via IBM IAM) or synthesizing grounded responses using the
   local Enterprise RAG pipeline.
3. `get_bob_mcp_tools`: exposes MCP-compatible tool schemas for Bob Shell / IDE.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

import requests

from src.config import get_settings
from src.ibm.iam_client import IBMIAMClient
from src.monitoring.logger import get_logger
from src.monitoring.metrics import IBM_BOB_REQUESTS, IBM_BOB_SECURITY_FLAGS
from src.utils.exceptions import IBMIntegrationError

logger = get_logger(__name__)

BobMode = Literal["ask", "plan", "agent"]

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{16,}\b")),
    (
        "generic_secret_assignment",
        re.compile(r"(?i)\b(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
    ),
]

_RISKY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("destructive_shell", re.compile(r"\brm\s+-rf\s+/")),
    ("destructive_sql", re.compile(r"(?i)\b(DROP\s+TABLE|TRUNCATE\s+TABLE)\b")),
    ("unsafe_eval", re.compile(r"\b(eval|exec)\s*\(")),
]


@dataclass
class SecurityScanResult:
    safe: bool
    findings: list[dict[str, str]] = field(default_factory=list)
    redacted_text: str = ""


class BobSecurityScanner:
    """Scans text for leaked credentials and risky code/command patterns."""

    def scan_and_redact(self, text: str) -> SecurityScanResult:
        findings: list[dict[str, str]] = []
        redacted = text

        for name, pattern in _SECRET_PATTERNS:
            if pattern.search(redacted):
                findings.append({"category": "secret_leak", "rule": name, "severity": "high"})
                IBM_BOB_SECURITY_FLAGS.labels(category="secret_leak").inc()
                redacted = pattern.sub("[REDACTED_BY_IBM_BOB_GUARDRAIL]", redacted)

        for name, pattern in _RISKY_PATTERNS:
            if pattern.search(redacted):
                findings.append({"category": "risky_pattern", "rule": name, "severity": "medium"})
                IBM_BOB_SECURITY_FLAGS.labels(category="risky_pattern").inc()

        return SecurityScanResult(
            safe=len(findings) == 0,
            findings=findings,
            redacted_text=redacted,
        )


class IBMBobClient:
    """Client & grounded adapter for IBM Bob Ask / Plan / Agent workflows."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        iam_client: IBMIAMClient | None = None,
        scanner: BobSecurityScanner | None = None,
    ):
        settings = get_settings()
        self.base_url = (base_url if base_url is not None else settings.ibm_bob_base_url).rstrip(
            "/"
        )
        bob_key = (
            api_key
            if api_key is not None
            else (settings.ibm_bob_api_key or settings.ibm_cloud_api_key)
        )
        self.iam_client = iam_client or IBMIAMClient(api_key=bob_key)
        self.scanner = scanner or BobSecurityScanner()
        self.security_scan_enabled = settings.ibm_bob_security_scan
        self.timeout_seconds = settings.ibm_bob_timeout_seconds

    @property
    def is_remote_configured(self) -> bool:
        return bool(self.base_url and self.iam_client.is_configured)

    def assist(
        self,
        prompt: str,
        mode: BobMode = "ask",
        rag_pipeline: Any | None = None,
        namespace: str = "default",
        ecosystem: str | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """
        Execute an IBM Bob workflow (`ask`, `plan`, or `agent`).

        If `IBM_BOB_BASE_URL` and IBM IAM credentials are configured, delegates to
        the remote IBM Bob gateway enriched with RAG context. Otherwise, runs
        grounded local synthesis via the provided `rag_pipeline`.
        """
        if mode not in ("ask", "plan", "agent"):
            IBM_BOB_REQUESTS.labels(mode=str(mode), status="invalid_mode").inc()
            raise IBMIntegrationError(
                f"Unsupported IBM Bob mode '{mode}'. Use 'ask', 'plan', or 'agent'."
            )

        security_findings: list[dict[str, str]] = []
        working_prompt = prompt
        if self.security_scan_enabled:
            in_scan = self.scanner.scan_and_redact(prompt)
            working_prompt = in_scan.redacted_text
            security_findings.extend(in_scan.findings)

        framed_prompt = self._frame_prompt(working_prompt, mode=mode, ecosystem=ecosystem)

        if self.is_remote_configured:
            result = self._call_remote_bob(
                prompt=framed_prompt,
                mode=mode,
                ecosystem=ecosystem,
                namespace=namespace,
            )
        elif rag_pipeline is not None:
            rag_res = rag_pipeline.query(framed_prompt, top_k=top_k, use_cache=False)
            result = {
                "mode": mode,
                "answer": rag_res["answer"],
                "sources": rag_res.get("sources", []),
                "usage": rag_res.get("usage", {}),
                "backend": "local_rag_grounded",
            }
        else:
            IBM_BOB_REQUESTS.labels(mode=mode, status="error").inc()
            raise IBMIntegrationError(
                "Neither remote IBM Bob gateway nor local RAG pipeline is available."
            )

        if self.security_scan_enabled and isinstance(result.get("answer"), str):
            out_scan = self.scanner.scan_and_redact(result["answer"])
            result["answer"] = out_scan.redacted_text
            security_findings.extend(out_scan.findings)

        result["security_scan"] = {
            "enabled": self.security_scan_enabled,
            "clean": len(security_findings) == 0,
            "findings": security_findings,
        }
        IBM_BOB_REQUESTS.labels(mode=mode, status="success").inc()
        return result

    @staticmethod
    def _frame_prompt(prompt: str, mode: BobMode, ecosystem: str | None = None) -> str:
        eco_note = f" Target ecosystem: {ecosystem}." if ecosystem else ""
        if mode == "plan":
            return (
                f"[IBM Bob Plan Mode]{eco_note} Produce a concise, numbered, "
                f"security-conscious implementation plan grounded in the context for: {prompt}"
            )
        if mode == "agent":
            return (
                f"[IBM Bob Agent Mode]{eco_note} Identify concrete actions, impacted "
                f"components, and verification steps grounded in the context for: {prompt}"
            )
        return f"[IBM Bob Ask Mode]{eco_note} {prompt}"

    def _call_remote_bob(
        self,
        prompt: str,
        mode: BobMode,
        ecosystem: str | None,
        namespace: str,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/v1/bob/assist"
        headers = self.iam_client.get_auth_headers()
        headers["Content-Type"] = "application/json"
        payload = {
            "prompt": prompt,
            "mode": mode,
            "namespace": namespace,
            "ecosystem": ecosystem,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_seconds)
            if resp.status_code == 401:
                headers = self.iam_client.get_auth_headers(force_refresh=True)
                headers["Content-Type"] = "application/json"
                resp = requests.post(
                    url, headers=headers, json=payload, timeout=self.timeout_seconds
                )
            resp.raise_for_status()
            data = resp.json()
            data.setdefault("mode", mode)
            data.setdefault("sources", [])
            data.setdefault("usage", {})
            data["backend"] = "ibm_bob_remote"
            return data
        except Exception as exc:
            IBM_BOB_REQUESTS.labels(mode=mode, status="error").inc()
            logger.error("ibm_bob_remote_failed", mode=mode, error=str(exc))
            raise IBMIntegrationError(f"IBM Bob remote request failed: {exc}") from exc


def get_bob_mcp_tools() -> list[dict[str, Any]]:
    """Return MCP-compatible tool descriptors for IBM Bob IDE / Bob Shell."""
    return [
        {
            "name": "enterprise_rag_ask",
            "description": "Query the Enterprise RAG knowledge base in IBM Bob Ask mode.",
            "inputSchema": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": {"type": "string", "description": "Engineering or domain question"},
                    "namespace": {"type": "string", "default": "default"},
                    "ecosystem": {"type": "string", "description": "e.g. java, python, zos, ibmi"},
                },
            },
        },
        {
            "name": "enterprise_rag_plan",
            "description": "Generate a grounded modernization or implementation plan in IBM Bob Plan mode.",
            "inputSchema": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": {"type": "string", "description": "Goal or modernization objective"},
                    "namespace": {"type": "string", "default": "default"},
                    "ecosystem": {"type": "string"},
                },
            },
        },
    ]
