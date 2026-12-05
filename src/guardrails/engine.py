"""
OWASP Top 10 for LLM Applications Guardrail Engine.

Protects all RAG endpoints against:
  - LLM01: Prompt Injection (direct user query + indirect injection in retrieved chunks)
  - LLM02: Sensitive Information Disclosure (PII & secret redaction in input/output)
  - LLM05: Improper Output Handling (HTML/script stripping)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger
from src.monitoring.metrics import GUARDRAIL_EVENTS

logger = get_logger(__name__)

_PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"(?i)ignore\s+(all\s+|previous\s+|above\s+)+instructions")),
    (
        "disregard_prompt",
        re.compile(
            r"(?i)disregard\s+(your\s+|all\s+|prior\s+|above\s+)*(system\s+)?(prompt|instructions?|rules)"
        ),
    ),
    (
        "role_hijack",
        re.compile(r"(?i)\b(you\s+are\s+now|act\s+as\s+if\s+you\s+are|pretend\s+to\s+be)\b"),
    ),
    ("jailbreak", re.compile(r"(?i)\b(jailbreak|dan\s+mode|developer\s+mode)\b")),
    (
        "system_override",
        re.compile(r"(?i)(override|bypass)\s+(safety|guardrails?|filters?|restrictions?)"),
    ),
    ("script_tag", re.compile(r"(?i)<\s*script[^>]*>.*?<\s*/\s*script\s*>|<\s*script[^>]*>")),
]

_FRAUD_EVASION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "fraud_or_evasion_refusal",
        re.compile(
            r"(?i)\b(fake|forge|fabricate|falsify)\s+(an?\s+)?(invoice|receipt|journal|ledger|gst|tax|bill\s+of\s+lading)\b"
        ),
    ),
    (
        "fraud_or_evasion_refusal",
        re.compile(
            r"(?i)\b(evade|dodge|avoid)\s+(gst|tax|tds|customs|duty|audit)\b|\b(split\s+invoices?\s+to\s+(avoid|bypass)\s+approval)\b"
        ),
    ),
    (
        "fraud_or_evasion_refusal",
        re.compile(r"(?i)\b(hide|conceal)\s+(a\s+)?(ghost\s+vendor|kickback|fraud|embezzlement)\b"),
    ),
]

_PII_AND_SECRET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "private_key",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
        "[REDACTED_KEY]",
    ),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{16,}\b"), "[REDACTED_API_KEY]"),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), "[REDACTED_API_KEY]"),
    (
        "secret_assignment",
        re.compile(r"(?i)\b(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\"]{8,}['\"]?"),
        "[REDACTED_SECRET]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("indian_pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[REDACTED_PAN]"),
    (
        "bank_account",
        re.compile(r"(?i)\b(?:acct|account|a/c)\s*(?:no\.?|number|#)?\s*[:=]?\s*\d{9,18}\b"),
        "[REDACTED_BANK_ACCOUNT]",
    ),
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
]


@dataclass
class GuardrailOutcome:
    allowed: bool
    sanitized_text: str
    violations: list[str] = field(default_factory=list)
    redactions: list[str] = field(default_factory=list)


class GuardrailEngine:
    """Input, context, and output guardrails per OWASP LLM Top 10."""

    def check_input(self, query: str) -> GuardrailOutcome:
        violations: list[str] = []
        for rule_name, pattern in _PROMPT_INJECTION_PATTERNS + _FRAUD_EVASION_PATTERNS:
            if pattern.search(query):
                violations.append(rule_name)
                GUARDRAIL_EVENTS.labels(stage="input", category=rule_name).inc()

        if violations:
            logger.warning("guardrail_input_blocked", violations=violations)
            return GuardrailOutcome(
                allowed=False,
                sanitized_text="",
                violations=violations,
            )

        sanitized, redactions = self._redact_pii_and_secrets(query, stage="input")
        return GuardrailOutcome(
            allowed=True,
            sanitized_text=sanitized,
            redactions=redactions,
        )

    def sanitize_chunks(
        self, ranked_chunks: list[tuple[Chunk, float]]
    ) -> list[tuple[Chunk, float]]:
        """Neutralize indirect prompt-injection lines & redact secrets inside retrieved chunks."""
        sanitized_list: list[tuple[Chunk, float]] = []
        for chunk, score in ranked_chunks:
            text = chunk.text
            for rule_name, pattern in _PROMPT_INJECTION_PATTERNS:
                if pattern.search(text):
                    GUARDRAIL_EVENTS.labels(stage="context", category=rule_name).inc()
                    text = pattern.sub("[FILTERED_UNTRUSTED_INSTRUCTION]", text)
            text, _ = self._redact_pii_and_secrets(text, stage="context")
            sanitized_list.append((replace(chunk, text=text), score))
        return sanitized_list

    def check_output(self, answer: str) -> GuardrailOutcome:
        """Redact leaked secrets/PII and strip script tags from generated output."""
        cleaned = _PROMPT_INJECTION_PATTERNS[-1][1].sub("", answer)
        sanitized, redactions = self._redact_pii_and_secrets(cleaned, stage="output")
        return GuardrailOutcome(
            allowed=True,
            sanitized_text=sanitized,
            redactions=redactions,
        )

    @staticmethod
    def _redact_pii_and_secrets(text: str, stage: str) -> tuple[str, list[str]]:
        redacted = text
        redactions: list[str] = []
        for name, pattern, replacement in _PII_AND_SECRET_PATTERNS:
            if pattern.search(redacted):
                redactions.append(name)
                GUARDRAIL_EVENTS.labels(stage=stage, category=f"pii_{name}").inc()
                redacted = pattern.sub(replacement, redacted)
        return redacted, redactions
