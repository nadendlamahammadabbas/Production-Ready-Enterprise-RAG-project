"""Phase 9 API integration tests for Finance Audit, Logistics, SQL, and Audit Trail."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from src.api import domain_router
from src.api.main import app
from src.config import get_settings


class TestPhase9DomainAPI:
    def test_audit_logistics_sql_and_audit_log_endpoints(self, tmp_path: Path, monkeypatch) -> None:
        settings = get_settings()
        monkeypatch.setattr(settings, "database_path", tmp_path / "app.db")
        monkeypatch.setattr(settings, "api_key", "test-secret-key")
        monkeypatch.setattr(settings, "auth_mode", "api_key")
        domain_router._audit_log = None

        client = TestClient(app)
        headers = {"Authorization": "Bearer test-secret-key"}

        seed_res = client.post(
            "/api/v1/seed-demo",
            json={"org_id": "org_api", "seed": 42},
            headers=headers,
        )
        assert seed_res.status_code == 200
        assert seed_res.json()["planted_anomalies"] == 10

        audit_res = client.post(
            "/api/v1/audit/run",
            json={"org_id": "org_api", "persist": True},
            headers=headers,
        )
        assert audit_res.status_code == 200
        audit_data = audit_res.json()
        assert audit_data["findings_count"] >= 7
        assert "INR" in audit_data["ap_aging"]

        log_res = client.post(
            "/api/v1/logistics/run",
            json={"org_id": "org_api", "persist": True},
            headers=headers,
        )
        assert log_res.status_code == 200
        log_data = log_res.json()
        assert log_data["findings_count"] >= 3
        assert log_data["total_demurrage_days"] >= 3

        findings_res = client.get("/api/v1/findings?org_id=org_api", headers=headers)
        assert findings_res.status_code == 200
        assert findings_res.json()["count"] >= 10

        sql_res = client.post(
            "/api/v1/sql/query",
            json={"question": "Show top vendors and invoices", "org_id": "org_api"},
            headers=headers,
        )
        assert sql_res.status_code == 200
        assert "SELECT" in sql_res.json()["sql"].upper()
        assert sql_res.json()["row_count"] >= 1

        trail_res = client.get("/api/v1/audit-log?org_id=org_api", headers=headers)
        assert trail_res.status_code == 200
        assert trail_res.json()["integrity_valid"] is True
        assert len(trail_res.json()["events"]) >= 4
