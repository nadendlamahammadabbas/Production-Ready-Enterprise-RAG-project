"""Phase 5 tests for versioned rules config and deterministic FinancialAuditEngine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from src.analytics.audit_engine import FinancialAuditEngine
from src.analytics.findings import load_audit_rules, persist_findings
from src.analytics.synthetic_generator import generate_synthetic_benchmark
from src.storage.models import Finding


class TestFinancialAuditEngine:
    def test_rules_config_has_version_and_citations(self) -> None:
        rules = load_audit_rules()
        assert rules["version"] == "2026.1"
        assert "source_citation" in rules["three_way_match"]
        assert "source_citation" in rules["gst_tds"]

    def test_detects_all_planted_finance_anomalies(self, tmp_path: Path) -> None:
        db_path = tmp_path / "audit_test.db"
        db_url = f"sqlite:///{db_path}"
        generate_synthetic_benchmark(db_url=db_url, seed=42, org_id="default")

        engine_sql = create_engine(db_url)
        with Session(engine_sql) as session:
            engine = FinancialAuditEngine()
            report = engine.run_all_audit_checks(session, org_id="default", as_of=date(2026, 6, 1))
            rules_hit = {f.rule for f in report.findings}
            assert "THREE_WAY_MATCH_PRICE" in rules_hit
            assert "DUPLICATE_INVOICE" in rules_hit
            assert "SPLIT_INVOICE_THRESHOLD" in rules_hit
            assert "GHOST_VENDOR_CHECK" in rules_hit
            assert "GST_RATE_VALIDATION" in rules_hit
            assert "GL_GLOBAL_OUTLIER" in rules_hit
            assert "VENDOR_LOCAL_OUTLIER" in rules_hit
            assert all(f.status == "flag_for_human_review" for f in report.findings)
            assert isinstance(report.total_amount_at_risk(), Decimal)
            assert "INR" in report.ap_aging

            saved = persist_findings(session, report.findings, org_id="default")
            assert saved == len(report.findings)
            assert session.query(Finding).count() == len(report.findings)
        engine_sql.dispose()
