"""
Structured JSON logging so logs are machine-parseable in production
(e.g. ingested by Datadog / ELK / CloudWatch).
"""

import logging
import re
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

from src.config import get_settings

_LOG_REDACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9\-_]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[REDACTED_PAN]"),
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (
        re.compile(r"(?i)\b(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\"]{6,}['\"]?"),
        "[REDACTED_SECRET]",
    ),
]


def redact_log_value(val: Any) -> Any:
    if isinstance(val, str):
        out = val
        for pat, repl in _LOG_REDACT_PATTERNS:
            out = pat.sub(repl, out)
        return out
    if isinstance(val, dict):
        return {k: redact_log_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [redact_log_value(v) for v in val]
    return val


def _redact_sensitive_processor(
    _logger: Any, _method_name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    for k in list(event_dict.keys()):
        event_dict[k] = redact_log_value(event_dict[k])
    return event_dict


def configure_logging() -> None:
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            _redact_sensitive_processor,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str):
    return structlog.get_logger(name)
