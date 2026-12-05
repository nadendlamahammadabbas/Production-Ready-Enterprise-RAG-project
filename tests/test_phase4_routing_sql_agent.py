"""
Phase 4 tests: QueryRouter, safe read-only TextToSQLEngine (SQLi & RBAC guards),
EntityGraphIndex multi-hop traversal, and BoundedAgent trace.
"""

from __future__ import annotations

import pytest
from src.agents import (
    BoundedAgent,
    QueryRouter,
    SQLValidationError,
    TextToSQLEngine,
    validate_safe_sql,
)
from src.analytics.synthetic_generator import generate_synthetic_benchmark
from src.retrieval.graph_rag import EntityGraphIndex


class TestQueryRouter:
    def test_routes_all_four_intents(self):
        router = QueryRouter()
        assert router.route("What does ISA 240 say about fraud?").route == "rag"
        assert router.route("How many open invoices do we have?").route == "sql"
        assert router.route("Run three-way match and duplicate check").route == "audit"
        assert (
            router.route("Check our refund policy and calculate total open invoices").route
            == "agent"
        )


class TestSafeTextToSQL:
    @pytest.mark.parametrize(
        "bad_sql",
        [
            "",
            "DROP TABLE invoices",
            "DELETE FROM invoices WHERE org_id = :org_id",
            "SELECT * FROM invoices WHERE org_id = :org_id; DROP TABLE vendors;",
            "SELECT * FROM invoices WHERE org_id = :org_id -- comment",
            "SELECT * FROM audit_log WHERE org_id = :org_id",
            "SELECT * FROM sqlite_master WHERE org_id = :org_id",
            "SELECT * FROM invoices",  # missing :org_id tenant filter
            "PRAGMA table_info(invoices)",
        ],
    )
    def test_rejects_unsafe_sql(self, bad_sql: str):
        with pytest.raises(SQLValidationError):
            validate_safe_sql(bad_sql)

    def test_enforces_limit_cap_and_executes_read_only_on_benchmark(self, tmp_path):
        db_url = f"sqlite:///{tmp_path / 'sql_bench.db'}"
        generate_synthetic_benchmark(db_url=db_url, seed=42, org_id="org_1")

        capped = validate_safe_sql(
            "SELECT id FROM invoices WHERE org_id = :org_id LIMIT 5000", max_limit=50
        )
        assert "LIMIT 50" in capped

        engine = TextToSQLEngine(db_url=db_url, max_limit=50)
        res_unverified = engine.query("Show unverified ghost vendors", org_id="org_1")
        assert res_unverified.row_count == 1
        assert res_unverified.rows[0]["id"] == "VND-GHOST-999"

        # Tenant isolation: org_2 sees 0 rows
        res_other_org = engine.query("Show unverified ghost vendors", org_id="org_2")
        assert res_other_org.row_count == 0

        res_inv = engine.query("Check negative stock in inventory", org_id="org_1")
        assert res_inv.rows[0]["quantity_on_hand"] == -18


class TestEntityGraphAndBoundedAgent:
    def test_graph_traversal_and_bounded_agent_trace(self, tmp_path):
        db_url = f"sqlite:///{tmp_path / 'agent_bench.db'}"
        generate_synthetic_benchmark(db_url=db_url, seed=42, org_id="default")

        graph = EntityGraphIndex()
        edges = graph.build_from_db(db_url=db_url, org_id="default")
        assert edges > 0

        ctx = graph.query_context("Inspect PO-0003")
        assert "INV-ANOM-PRICE" in ctx

        sql_engine = TextToSQLEngine(db_url=db_url)
        agent = BoundedAgent(sql_engine=sql_engine, graph_index=graph, max_steps=4)

        res = agent.run(
            "What does our policy say and how many total invoices exist for PO-0003?",
            org_id="default",
            rag_fn=lambda q: {
                "answer": "Policy requires 3-way match [Source 1].",
                "sources": [{"index": 1}],
            },
        )
        assert res.route == "agent"
        assert res.sql_used is not None
        assert len(res.trace) <= 4
        assert "INV-ANOM-PRICE" in res.graph_context
        assert "3-way match" in res.answer
