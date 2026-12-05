"""
Finance Auditing & Logistics Management API router.

Exposes deterministic audit checks, logistics & rate-card analytics,
safe read-only text-to-SQL, findings query, and immutable audit trail endpoints.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from src.agents.text_to_sql import TextToSQLEngine
from src.analytics.audit_engine import FinancialAuditEngine
from src.analytics.findings import persist_findings
from src.analytics.flag_explainer import BoundedFlagExplainer
from src.analytics.logistics_engine import LogisticsEngine
from src.analytics.synthetic_generator import generate_synthetic_benchmark
from src.api.security import enforce_rate_limit, verify_api_key
from src.audit_log import ImmutableAuditLog
from src.config import get_settings
from src.ibm.iam_client import CallerIdentity
from src.monitoring.metrics import AUDIT_FINDINGS_EMITTED
from src.monitoring.tracing import trace_span
from src.storage.models import Base, Finding

router = APIRouter(prefix="/api/v1", tags=["Finance Audit & Logistics"])

_audit_log: ImmutableAuditLog | None = None


def get_audit_log() -> ImmutableAuditLog:
    global _audit_log
    if _audit_log is None:
        settings = get_settings()
        log_path = settings.database_path.parent / "audit_trail.jsonl"
        _audit_log = ImmutableAuditLog(log_path=log_path)
    return _audit_log


def _get_relational_db_url() -> str:
    settings = get_settings()
    db_file = settings.database_path.parent / "enterprise_finance.db"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_file}"


class RunCheckRequest(BaseModel):
    org_id: str = Field(default="default", min_length=1, max_length=64)
    persist: bool = True


class SQLQuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    org_id: str = Field(default="default", min_length=1, max_length=64)


class SeedDemoRequest(BaseModel):
    org_id: str = Field(default="default", min_length=1, max_length=64)
    seed: int = 42


@router.post("/seed-demo", dependencies=[Depends(enforce_rate_limit)])
def seed_demo_data(
    req: SeedDemoRequest,
    identity: CallerIdentity = Depends(verify_api_key),
) -> dict[str, Any]:
    """Seed deterministic synthetic finance & logistics data (never real PII)."""
    db_url = _get_relational_db_url()
    labels = generate_synthetic_benchmark(db_url=db_url, seed=req.seed, org_id=req.org_id)
    get_audit_log().record(
        org_id=req.org_id,
        actor=identity.subject,
        action="seed_demo",
        resource="relational_db",
        details={"seed": req.seed, "planted_anomalies": len(labels)},
    )
    return {"status": "seeded", "org_id": req.org_id, "planted_anomalies": len(labels)}


@router.post("/audit/run", dependencies=[Depends(enforce_rate_limit)])
def run_financial_audit(
    req: RunCheckRequest,
    identity: CallerIdentity = Depends(verify_api_key),
) -> dict[str, Any]:
    db_url = _get_relational_db_url()
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    try:
        with (
            trace_span("api.audit.run", attributes={"org_id": req.org_id}),
            Session(engine) as session,
        ):
            report = FinancialAuditEngine().run_all_audit_checks(session, org_id=req.org_id)
            ranked = BoundedFlagExplainer(llm_fn=None, batch_size=5).explain_in_batches(
                report.findings
            )
            if req.persist and ranked:
                persist_findings(session, ranked, org_id=req.org_id)
            for f in ranked:
                AUDIT_FINDINGS_EMITTED.labels(
                    domain=f.domain, severity=f.severity, rule=f.rule
                ).inc()
    finally:
        engine.dispose()

    get_audit_log().record(
        org_id=req.org_id,
        actor=identity.subject,
        action="run_financial_audit",
        resource="finance_tables",
        details={"findings_count": len(ranked)},
    )
    return {
        "org_id": report.org_id,
        "rule_version": report.rule_version,
        "findings_count": len(ranked),
        "total_amount_at_risk": str(report.total_amount_at_risk()),
        "ap_aging": {
            cur: {k: str(v) for k, v in buckets.items()} for cur, buckets in report.ap_aging.items()
        },
        "benford_stats": report.benford_stats,
        "bank_reconciliation": report.bank_reconciliation,
        "findings": [f.to_dict() for f in ranked],
    }


@router.post("/logistics/run", dependencies=[Depends(enforce_rate_limit)])
def run_logistics_checks(
    req: RunCheckRequest,
    identity: CallerIdentity = Depends(verify_api_key),
) -> dict[str, Any]:
    db_url = _get_relational_db_url()
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    try:
        with (
            trace_span("api.logistics.run", attributes={"org_id": req.org_id}),
            Session(engine) as session,
        ):
            report = LogisticsEngine().run_all_logistics_checks(session, org_id=req.org_id)
            ranked = BoundedFlagExplainer(llm_fn=None, batch_size=5).explain_in_batches(
                report.findings
            )
            if req.persist and ranked:
                persist_findings(session, ranked, org_id=req.org_id)
            for f in ranked:
                AUDIT_FINDINGS_EMITTED.labels(
                    domain=f.domain, severity=f.severity, rule=f.rule
                ).inc()
    finally:
        engine.dispose()

    get_audit_log().record(
        org_id=req.org_id,
        actor=identity.subject,
        action="run_logistics_checks",
        resource="logistics_tables",
        details={"findings_count": len(ranked), "otif_rate": report.otif_rate},
    )
    return {
        "org_id": report.org_id,
        "rule_version": report.rule_version,
        "otif_rate": report.otif_rate,
        "avg_transit_days": report.avg_transit_days,
        "total_demurrage_days": report.total_demurrage_days,
        "total_demurrage_exposure": str(report.total_demurrage_exposure),
        "total_amount_at_risk": str(report.total_amount_at_risk()),
        "findings_count": len(ranked),
        "findings": [f.to_dict() for f in ranked],
    }


@router.get("/findings", dependencies=[Depends(enforce_rate_limit)])
def list_findings(
    org_id: str = Query(default="default"),
    domain: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    _identity: CallerIdentity = Depends(verify_api_key),
) -> dict[str, Any]:
    db_url = _get_relational_db_url()
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    try:
        with Session(engine) as session:
            q = session.query(Finding).filter(Finding.org_id == org_id)
            if domain:
                q = q.filter(Finding.domain == domain)
            rows = q.order_by(Finding.created_at.desc()).limit(limit).all()
            items = [
                {
                    "id": r.id,
                    "domain": r.domain,
                    "anomaly_type": r.anomaly_type,
                    "severity": r.severity,
                    "rule": r.rule_id,
                    "title": r.title,
                    "amount_at_risk": str(r.amount_at_risk),
                    "currency": r.currency,
                    "next_step": r.next_step,
                    "status": r.status,
                }
                for r in rows
            ]
    finally:
        engine.dispose()
    return {"org_id": org_id, "count": len(items), "findings": items}


@router.post("/sql/query", dependencies=[Depends(enforce_rate_limit)])
def run_safe_sql(
    req: SQLQuestionRequest,
    identity: CallerIdentity = Depends(verify_api_key),
) -> dict[str, Any]:
    db_url = _get_relational_db_url()
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    engine.dispose()

    sql_engine = TextToSQLEngine(db_url=db_url)
    result = sql_engine.query(req.question, org_id=req.org_id)
    get_audit_log().record(
        org_id=req.org_id,
        actor=identity.subject,
        action="sql_query",
        resource="relational_db",
        details={"sql": result.sql, "row_count": result.row_count},
    )
    return {
        "sql": result.sql,
        "columns": result.columns,
        "rows": result.rows,
        "row_count": result.row_count,
    }


@router.get("/audit-log", dependencies=[Depends(enforce_rate_limit)])
def get_audit_trail(
    org_id: str = Query(default="default"),
    limit: int = Query(default=50, ge=1, le=200),
    _identity: CallerIdentity = Depends(verify_api_key),
) -> dict[str, Any]:
    log = get_audit_log()
    valid, failed_seq = log.verify_integrity()
    events = [asdict(e) for e in log.query(org_id=org_id, limit=limit)]
    return {
        "org_id": org_id,
        "integrity_valid": valid,
        "failed_seq": failed_seq,
        "events": events,
    }
