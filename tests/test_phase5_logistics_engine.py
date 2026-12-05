"""Phase 5 tests for LogisticsEngine, rate-card reconciliation, inventory, and forecasting."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from src.analytics.logistics_engine import (
    LogisticsEngine,
    compute_safety_stock_and_rop,
    forecast_demand_with_backtest,
)
from src.analytics.synthetic_generator import generate_synthetic_benchmark


class TestLogisticsEngine:
    def test_detects_all_planted_logistics_anomalies(self, tmp_path: Path) -> None:
        db_path = tmp_path / "logistics_test.db"
        db_url = f"sqlite:///{db_path}"
        generate_synthetic_benchmark(db_url=db_url, seed=42, org_id="default")

        engine_sql = create_engine(db_url)
        with Session(engine_sql) as session:
            engine = LogisticsEngine()
            report = engine.run_all_logistics_checks(session, org_id="default")
            rules_hit = {f.rule for f in report.findings}
            assert "OTIF_SLA_BREACH" in rules_hit
            assert "FREIGHT_RATE_CARD_MATCH" in rules_hit
            assert "NEGATIVE_STOCK_CHECK" in rules_hit
            assert 0.0 <= report.otif_rate <= 1.0
            assert report.total_demurrage_days >= 3
            assert all(f.status == "flag_for_human_review" for f in report.findings)
        engine_sql.dispose()

    def test_forecast_backtest_and_safety_stock(self) -> None:
        series = [Decimal(str(x)) for x in [100, 105, 102, 108, 110, 112, 115, 118]]
        res = forecast_demand_with_backtest(series, horizon=3)
        assert len(res.forecasts) == 3
        assert res.best_method in {"moving_average", "exponential_smoothing"}
        assert res.baseline_mae >= 0.0
        assert res.exp_smoothing_mae >= 0.0

        safety, rop = compute_safety_stock_and_rop(
            avg_daily_demand=20.0, demand_std_dev=4.0, lead_time_days=5
        )
        assert safety > 0
        assert rop == 100 + safety
