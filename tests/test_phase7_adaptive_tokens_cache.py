"""Phase 7 tests for role-aware adaptive planning, fact-preserving token budget, and keyed cache."""

from __future__ import annotations

import numpy as np
from src.cache.semantic_cache import SemanticCache
from src.generation.adaptive import AdaptiveAnswerPlanner
from src.generation.token_budget import TokenBudgetManager
from src.ingestion.chunker import Chunk


class TestPhase7AdaptiveTokensAndCache:
    def test_role_detection_workpaper_intent_and_memory(self) -> None:
        planner = AdaptiveAnswerPlanner()
        plan1 = planner.plan(
            "Prepare an audit workpaper for three-way match exceptions.",
            session_id="sess-1",
            requested_style="concise",
        )
        assert plan1.intent == "workpaper"
        assert plan1.role == "auditor"
        assert plan1.style == "concise"
        assert "Auditor" in plan1.instruction

        # Follow-up in same session remembers role=auditor and style=concise
        plan2 = planner.plan("Plot the monthly trend chart.", session_id="sess-1")
        assert plan2.intent == "chart"
        assert plan2.role == "auditor"
        assert plan2.style == "concise"

        assert (
            planner.detect_role("Check OTIF and carrier rate card demurrage") == "logistics_manager"
        )
        assert (
            planner.detect_role("Review AP aging and GST ledger reconciliation")
            == "finance_manager"
        )

    def test_token_budget_preserves_numbers_and_dates_when_compressing(self) -> None:
        manager = TokenBudgetManager(max_context_tokens=150)
        filler = "Background narrative without specific figures or dates. " * 12
        text = (
            filler
            + "Invoice INV-101 dated 2026-04-15 totaled 23600.00 INR [Source 1]. "
            + "Additional general commentary."
        )
        chunks = [
            (
                Chunk(
                    text=text,
                    chunk_id="c1",
                    doc_id="d1",
                    chunk_index=0,
                    metadata={"filename": "inv.pdf"},
                ),
                0.95,
            )
        ]
        packed, stats = manager.pack_context(chunks, budget=80)
        assert len(packed) == 1
        assert "23600.00" in packed[0][0].text
        assert "2026-04-15" in packed[0][0].text
        assert stats.tokens_after <= 80

    def test_semantic_cache_keyed_by_data_version_and_role(self) -> None:
        cache = SemanticCache(threshold=0.90, ttl_seconds=60)
        emb = np.array([1.0, 0.0, 0.0], dtype="float32")
        payload = {"answer": "OTIF is 95.45%"}

        cache.set("default", emb, payload, data_version="2026-04-01", role="logistics_manager")
        assert (
            cache.get("default", emb, data_version="2026-04-01", role="logistics_manager")
            == payload
        )
        # Different data_version or role must miss
        assert (
            cache.get("default", emb, data_version="2026-04-02", role="logistics_manager") is None
        )
        assert cache.get("default", emb, data_version="2026-04-01", role="auditor") is None

        cache.invalidate_namespace("default")
        assert (
            cache.get("default", emb, data_version="2026-04-01", role="logistics_manager") is None
        )
