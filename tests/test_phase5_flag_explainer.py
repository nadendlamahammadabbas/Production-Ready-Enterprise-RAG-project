"""Phase 5 tests for BoundedFlagExplainer."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest
from src.analytics.findings import AuditFinding
from src.analytics.flag_explainer import BoundedFlagExplainer


def _make_finding(fid: str, sev: str, amt: str) -> AuditFinding:
    return AuditFinding(
        id=fid,
        domain="finance",
        anomaly_type="duplicate",
        severity=sev,
        rule="DUPLICATE_INVOICE",
        record_id=f"REC-{fid}",
        title=f"Flag {fid}",
        evidence={},
        amount_at_risk=Decimal(amt),
        currency="INR",
    )


class TestBoundedFlagExplainer:
    def test_rejects_large_batch_size(self) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            BoundedFlagExplainer(batch_size=25)

    def test_prioritizes_and_batches_llm_calls(self) -> None:
        findings = [
            _make_finding("F1", "low", "100.00"),
            _make_finding("F2", "critical", "5000.00"),
            _make_finding("F3", "high", "2000.00"),
            _make_finding("F4", "medium", "1500.00"),
            _make_finding("F5", "critical", "9000.00"),
            _make_finding("F6", "high", "3000.00"),
        ]
        calls: list[str] = []

        def fake_llm(prompt: str) -> str:
            calls.append(prompt)
            # Extract ids mentioned and return JSON explanations
            out = {f"F{i}": f"Explained F{i}" for i in range(1, 7)}
            return json.dumps(out)

        explainer = BoundedFlagExplainer(llm_fn=fake_llm, batch_size=3)
        ranked = explainer.explain_in_batches(findings)
        assert len(calls) == 2  # 6 findings / batch_size 3 = 2 batches
        assert ranked[0].id == "F5"
        assert ranked[0].priority_rank == 1
        assert ranked[-1].id == "F1"
        assert ranked[-1].priority_rank == 6
        assert all(f.explanation.startswith("Explained ") for f in ranked)

        # Deterministic offline fallback
        offline = BoundedFlagExplainer(llm_fn=None, batch_size=5).explain_in_batches(findings)
        assert all("[Deterministic Flag #" in f.explanation for f in offline)
