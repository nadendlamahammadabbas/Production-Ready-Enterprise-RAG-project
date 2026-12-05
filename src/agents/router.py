"""
Query Router for Finance Auditing & Logistics Management.

Routes incoming queries to:
  - "rag":   policy / compliance / standard / contract document questions
  - "sql":   structured numeric / KPI / aggregation queries
  - "audit": deterministic audit & anomaly tests
  - "agent": multi-hop / mixed queries combining documents AND structured data
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

RouteType = Literal["rag", "sql", "audit", "agent"]

_AUDIT_RE = re.compile(
    r"(?i)\b(three[- ]way match|3[- ]way|duplicate|split invoice|benford|anomaly|anomalies|"
    r"ghost vendor|rate[- ]card overcharge|negative stock|wrong tax|gst mismatch|"
    r"bank reconciliation|reconcile|audit test|flag(?:s|ged)?|outlier)\b"
)
_SQL_RE = re.compile(
    r"(?i)\b(how many|count|total|sum|average|avg|top \d+|list all|aging|"
    r"otif|stockout|inventory balance|shipments?|invoices?|vendors?|payments?|gl entries)\b"
)
_DOC_RE = re.compile(
    r"(?i)\b(policy|standard|isa\s+\d+|sa\s+\d+|ind\s+as|ifrs|incoterms?|coso|clause|"
    r"contract|sop|guideline|procedure|explain|why|what does .* say|rule)\b"
)


@dataclass(frozen=True)
class RouteDecision:
    route: RouteType
    reason: str


class QueryRouter:
    """Deterministic-first query router (zero-cost, auditable)."""

    def route(self, query: str) -> RouteDecision:
        q = query.strip()
        is_audit = bool(_AUDIT_RE.search(q))
        is_sql = bool(_SQL_RE.search(q))
        is_doc = bool(_DOC_RE.search(q))

        if (is_audit and is_doc) or (is_sql and is_doc):
            return RouteDecision(
                route="agent",
                reason="Mixed policy/document and structured-data/audit intent",
            )
        if is_audit:
            return RouteDecision(route="audit", reason="Deterministic audit/reconciliation test")
        if is_sql:
            return RouteDecision(route="sql", reason="Structured numeric/KPI query")
        return RouteDecision(route="rag", reason="Document/policy retrieval query")
