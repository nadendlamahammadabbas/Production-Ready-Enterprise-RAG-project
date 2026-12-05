"""Phase 8 tests for immutable hash-chained audit trail, RBAC/org isolation, log redaction, and tracing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import HTTPException
from src.api.security import authorize_role, enforce_org_access
from src.audit_log import ImmutableAuditLog
from src.monitoring.logger import redact_log_value
from src.monitoring.metrics import AUDIT_FINDINGS_EMITTED
from src.monitoring.tracing import get_span_recorder, trace_span


class TestPhase8GovernanceAndObservability:
    def test_immutable_audit_log_chain_and_tamper_detection(self, tmp_path: Path) -> None:
        log_file = tmp_path / "audit.jsonl"
        log = ImmutableAuditLog(log_path=log_file)
        e1 = log.record(
            org_id="org_a",
            actor="auditor_1",
            action="run_audit",
            resource="invoices",
            details={"count": 10},
        )
        e2 = log.record(
            org_id="org_a",
            actor="auditor_1",
            action="sql_query",
            resource="shipments",
        )
        assert e2.prev_hash == e1.entry_hash
        assert log.verify_integrity() == (True, None)
        assert len(log.query(org_id="org_a")) == 2
        assert len(log.query(org_id="org_b")) == 0

        # Tamper with line 1 and verify chain detects corruption at seq 1
        lines = log_file.read_text(encoding="utf-8").splitlines()
        tampered = json.loads(lines[0])
        tampered["actor"] = "attacker"
        lines[0] = json.dumps(tampered)
        log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        reloaded = ImmutableAuditLog(log_path=log_file)
        assert reloaded.verify_integrity() == (False, 1)

    def test_rbac_and_org_isolation(self) -> None:
        authorize_role("auditor", "audit")
        authorize_role("admin", "admin")
        with pytest.raises(HTTPException) as exc:
            authorize_role("viewer", "audit")
        assert exc.value.status_code == 403

        enforce_org_access("org_a", "org_a")
        with pytest.raises(HTTPException) as exc_org:
            enforce_org_access("org_a", "org_b")
        assert exc_org.value.status_code == 403

    def test_log_redaction_and_tracing_and_metrics(self) -> None:
        redacted = redact_log_value(
            {
                "msg": "key sk-1234567890abcdefghijklmnop for user@example.com",
                "pan": "ABCDE1234F",
            }
        )
        assert "[REDACTED_API_KEY]" in redacted["msg"]
        assert "[REDACTED_EMAIL]" in redacted["msg"]
        assert redacted["pan"] == "[REDACTED_PAN]"

        recorder = get_span_recorder()
        recorder.clear()
        with trace_span("audit.run", attributes={"org_id": "default"}):
            AUDIT_FINDINGS_EMITTED.labels(
                domain="finance", severity="high", rule="DUPLICATE_INVOICE"
            ).inc()
        spans = recorder.recent(5)
        assert len(spans) == 1
        assert spans[0].name == "audit.run"
        assert spans[0].status == "ok"
