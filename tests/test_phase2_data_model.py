"""Phase 2 tests: SQLAlchemy relational schema, Decimal precision, and synthetic benchmark."""

from __future__ import annotations

import json
from decimal import Decimal

from sqlalchemy import create_engine, func, inspect, select
from sqlalchemy.orm import Session
from src.analytics.synthetic_generator import ANOMALY_TYPES, generate_synthetic_benchmark
from src.storage.models import GeneralLedgerEntry, Invoice, Shipment


class TestRelationalDataModelAndBenchmark:
    def test_schema_creates_all_17_tables_and_plants_all_10_anomaly_types(self, tmp_path):
        db_path = tmp_path / "bench.db"
        labels_path = tmp_path / "labels.json"
        db_url = f"sqlite:///{db_path}"

        labels = generate_synthetic_benchmark(
            db_url=db_url, seed=42, org_id="org_test", labels_out_path=labels_path
        )
        assert len(labels) == 10
        assert {lbl.anomaly_type for lbl in labels} == set(ANOMALY_TYPES)
        assert labels_path.exists()

        exported = json.loads(labels_path.read_text(encoding="utf-8"))
        assert exported["anomaly_count"] == 10
        assert exported["seed"] == 42

        engine = create_engine(db_url, future=True)
        tables = set(inspect(engine).get_table_names())
        expected_tables = {
            "vendors",
            "customers",
            "carriers",
            "warehouses",
            "skus",
            "rate_cards",
            "purchase_orders",
            "goods_receipts",
            "invoices",
            "payments",
            "general_ledger_entries",
            "bank_transactions",
            "shipments",
            "shipment_events",
            "inventory",
            "documents",
            "findings",
        }
        assert expected_tables.issubset(tables)

        with Session(engine) as session:
            # Double-entry GL must balance exactly in Decimal
            totals = session.execute(
                select(
                    func.sum(GeneralLedgerEntry.debit_amount),
                    func.sum(GeneralLedgerEntry.credit_amount),
                )
            ).one()
            assert Decimal(str(totals[0])) == Decimal(str(totals[1]))
            assert Decimal(str(totals[0])) > Decimal("0")

            # Verify Decimal types on Invoice & Shipment
            inv = session.execute(select(Invoice).limit(1)).scalar_one()
            assert isinstance(inv.total_amount, Decimal)
            assert inv.currency == "INR"

            shp = session.execute(select(Shipment).limit(1)).scalar_one()
            assert isinstance(shp.freight_billed, Decimal)
            assert shp.ship_date is not None

    def test_generator_is_deterministic_by_seed(self, tmp_path):
        l1 = generate_synthetic_benchmark(db_url=f"sqlite:///{tmp_path / 'a.db'}", seed=99)
        l2 = generate_synthetic_benchmark(db_url=f"sqlite:///{tmp_path / 'b.db'}", seed=99)
        assert l1 == l2
