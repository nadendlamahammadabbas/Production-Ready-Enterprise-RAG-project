"""Evaluate Phase 5 deterministic audit & logistics engines against Phase 2 ground truth."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from src.analytics.audit_engine import FinancialAuditEngine
from src.analytics.logistics_engine import LogisticsEngine
from src.analytics.synthetic_generator import generate_synthetic_benchmark


def run_benchmark() -> dict[str, object]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = Path(tmp) / "phase5_bench.db"
        labels_path = Path(tmp) / "labels.json"
        db_url = f"sqlite:///{db_path}"
        generate_synthetic_benchmark(
            db_url=db_url, seed=42, org_id="default", labels_out_path=labels_path
        )
        gt = json.loads(labels_path.read_text(encoding="utf-8"))["labels"]

        engine_sql = create_engine(db_url)
        with Session(engine_sql) as session:
            audit_rep = FinancialAuditEngine().run_all_audit_checks(session, org_id="default")
            log_rep = LogisticsEngine().run_all_logistics_checks(session, org_id="default")
        engine_sql.dispose()

    all_findings = audit_rep.findings + log_rep.findings
    detected_pairs = {(f.rule, f.record_id) for f in all_findings}

    matched = 0
    for lbl in gt:
        rule = lbl["expected_rule"]
        rec = lbl["record_id"]
        if (rule, rec) in detected_pairs or any(
            f.rule == rule and (rec in f.record_id or f.record_id in rec) for f in all_findings
        ):
            matched += 1

    total_gt = len(gt)
    total_flagged = len(all_findings)
    recall = round(matched / total_gt, 4) if total_gt else 0.0
    precision = round(matched / total_flagged, 4) if total_flagged else 0.0

    return {
        "ground_truth_count": total_gt,
        "matched_ground_truth": matched,
        "total_flags_emitted": total_flagged,
        "recall_on_planted_anomalies": recall,
        "precision_all_rules": precision,
        "otif_rate": log_rep.otif_rate,
        "total_demurrage_days": log_rep.total_demurrage_days,
        "total_amount_at_risk_inr": str(
            audit_rep.total_amount_at_risk() + log_rep.total_amount_at_risk()
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
