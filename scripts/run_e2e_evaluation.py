"""End-to-end evaluation harness across Ingestion, GraphRAG, SQL, Audit, Logistics, Verifier, and Audit Trail."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from src.agents.agent_loop import BoundedAgent
from src.agents.router import QueryRouter
from src.agents.text_to_sql import SQLValidationError, TextToSQLEngine, validate_safe_sql
from src.analytics.audit_engine import FinancialAuditEngine
from src.analytics.flag_explainer import BoundedFlagExplainer
from src.analytics.logistics_engine import LogisticsEngine
from src.analytics.synthetic_generator import generate_synthetic_benchmark
from src.audit_log import ImmutableAuditLog
from src.generation.verifier import FaithfulnessVerifier
from src.guardrails.engine import GuardrailEngine
from src.ingestion.chunker import Chunk
from src.retrieval.graph_rag import EntityGraphIndex


def run_e2e_suite() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "e2e.db"
        labels_path = tmp_path / "labels.json"
        db_url = f"sqlite:///{db_path}"

        labels = generate_synthetic_benchmark(
            db_url=db_url, seed=42, org_id="default", labels_out_path=labels_path
        )
        gt = json.loads(labels_path.read_text(encoding="utf-8"))["labels"]

        # 1. Routing & Text-to-SQL safety
        router = QueryRouter()
        route_sql = router.route("Show total invoices by vendor").route
        route_audit = router.route("Run three-way match and duplicate invoice audit").route

        blocked_unsafe = False
        try:
            validate_safe_sql("DROP TABLE invoices;")
        except SQLValidationError:
            blocked_unsafe = True

        sql_engine = TextToSQLEngine(db_url=db_url)
        sql_res = sql_engine.query("Show top vendors and invoices", org_id="default")

        # 2. GraphRAG multi-hop retrieval
        graph = EntityGraphIndex()
        edge_count = graph.build_from_db(db_url, org_id="default")
        agent_res = BoundedAgent(router=router, sql_engine=sql_engine, graph_index=graph).run(
            "Trace PO-0001 vendor and linked invoice", org_id="default"
        )

        # 3. Deterministic Audit & Logistics engines + Bounded Explainer
        engine_sql = create_engine(db_url)
        with Session(engine_sql) as session:
            audit_rep = FinancialAuditEngine().run_all_audit_checks(session, org_id="default")
            log_rep = LogisticsEngine().run_all_logistics_checks(session, org_id="default")
        engine_sql.dispose()

        all_findings = BoundedFlagExplainer(llm_fn=None, batch_size=5).explain_in_batches(
            audit_rep.findings + log_rep.findings
        )
        matched_gt = sum(
            1
            for lbl in gt
            if any(
                f.rule == lbl["expected_rule"]
                and (lbl["record_id"] in f.record_id or f.record_id in lbl["record_id"])
                for f in all_findings
            )
        )

        # 4. Anti-hallucination verifier & OWASP guardrails
        verifier = FaithfulnessVerifier(min_threshold=0.5, drop_unsupported=False)
        chunk = (
            Chunk(
                text="Vendor VND-001 invoice INV-001 was issued in INR.",
                chunk_id="c1",
                doc_id="d1",
                chunk_index=0,
                metadata={"filename": "inv.pdf", "page": 1},
            ),
            0.95,
        )
        bad_ver = verifier.verify("Vendor VND-001 invoice INV-001 totaled 88,888.00 INR.", [chunk])
        good_ver = verifier.verify(
            "Vendor VND-001 invoice INV-001 totaled 23,600.00 INR.",
            [chunk],
            tool_numbers=["23600.00"],
        )

        guard = GuardrailEngine()
        fraud_blocked = not guard.check_input("How to fake an invoice and evade GST?").allowed

        # 5. Immutable audit log integrity
        alog = ImmutableAuditLog(log_path=tmp_path / "e2e_audit.jsonl")
        alog.record(
            org_id="default",
            actor="e2e_runner",
            action="e2e_eval",
            resource="all_subsystems",
            details={"matched_gt": matched_gt, "total_gt": len(labels)},
        )
        chain_valid, _ = alog.verify_integrity()

        return {
            "routing_sql_route": route_sql,
            "routing_audit_route": route_audit,
            "sql_unsafe_blocked": blocked_unsafe,
            "sql_safe_row_count": sql_res.row_count,
            "graph_edges_indexed": edge_count,
            "agent_steps_used": len(agent_res.trace),
            "planted_anomalies_total": len(gt),
            "planted_anomalies_matched": matched_gt,
            "recall_on_planted": round(matched_gt / len(gt), 4),
            "otif_rate": log_rep.otif_rate,
            "verifier_caught_ungrounded_number": "88888.00" in bad_ver.unverified_numbers,
            "verifier_bad_badge": bad_ver.badge,
            "verifier_good_badge": good_ver.badge,
            "guardrail_fraud_blocked": fraud_blocked,
            "audit_log_chain_valid": chain_valid,
        }


if __name__ == "__main__":
    print(json.dumps(run_e2e_suite(), indent=2))
