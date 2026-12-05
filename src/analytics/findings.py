"""
Structured audit and logistics finding schema + versioned rules loader.

All outputs are decision-support flags ("flag_for_human_review"), never audit
opinions, and all monetary amounts use `Decimal`.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from src.storage.models import Finding

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "config" / "audit_rules.json"


@dataclass
class AuditFinding:
    """Deterministic flag emitted by financial audit or logistics engines."""

    id: str
    domain: str  # "finance" | "logistics"
    anomaly_type: str
    severity: str  # "low" | "medium" | "high" | "critical"
    rule: str
    record_id: str
    title: str
    evidence: dict[str, Any]
    amount_at_risk: Decimal
    currency: str = "INR"
    as_of_date: date | None = None
    next_step: str = "Flag for human review"
    status: str = "flag_for_human_review"
    rule_version: str = "2026.1"
    explanation: str = ""
    priority_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["amount_at_risk"] = str(self.amount_at_risk)
        payload["as_of_date"] = self.as_of_date.isoformat() if self.as_of_date else None
        return payload


def make_finding_id(prefix: str = "FND") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10].upper()}"


def load_audit_rules(path: Path | None = None) -> dict[str, Any]:
    rules_path = path or DEFAULT_RULES_PATH
    with rules_path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    return data


def persist_findings(
    session: Session,
    findings: list[AuditFinding],
    org_id: str = "default",
) -> int:
    """Persist findings to the `findings` relational table."""
    count = 0
    for f in findings:
        row = Finding(
            id=f.id,
            org_id=org_id,
            domain=f.domain,
            anomaly_type=f.anomaly_type,
            severity=f.severity,
            rule_id=f.rule,
            title=f.title,
            evidence_json=json.dumps(f.evidence, default=str),
            amount_at_risk=f.amount_at_risk,
            currency=f.currency,
            next_step=f.next_step,
            status=f.status,
        )
        session.merge(row)
        count += 1
    session.commit()
    return count


@dataclass
class AuditSummaryMixin:
    """Shared report container helpers."""

    findings: list[AuditFinding] = field(default_factory=list)
