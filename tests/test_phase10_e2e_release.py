"""Phase 10 end-to-end release regression test."""

from __future__ import annotations

from scripts.run_e2e_evaluation import run_e2e_suite


class TestPhase10E2ERelease:
    def test_e2e_suite_all_gates_pass(self) -> None:
        metrics = run_e2e_suite()
        assert metrics["routing_sql_route"] == "sql"
        assert metrics["routing_audit_route"] == "audit"
        assert metrics["sql_unsafe_blocked"] is True
        assert metrics["sql_safe_row_count"] >= 1
        assert metrics["graph_edges_indexed"] > 0
        assert metrics["agent_steps_used"] >= 1
        assert metrics["recall_on_planted"] == 1.0
        assert metrics["verifier_caught_ungrounded_number"] is True
        assert metrics["verifier_good_badge"] == "Verified"
        assert metrics["guardrail_fraud_blocked"] is True
        assert metrics["audit_log_chain_valid"] is True
