"""
Seeded synthetic benchmark generator for Finance Auditing & Logistics Management.

Populates all 15 operational tables with realistic double-entry accounting,
procure-to-pay, and logistics shipment data, and plants 10 distinct, labeled
anomaly types for reproducible per-anomaly-type evaluation (inspired by
Gronewald et al., DFKI Synthetic General Ledger methodology).
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from src.storage.models import (
    SKU,
    BankTransaction,
    Base,
    Carrier,
    Customer,
    GeneralLedgerEntry,
    GoodsReceipt,
    Inventory,
    Invoice,
    Payment,
    PurchaseOrder,
    RateCard,
    Shipment,
    ShipmentEvent,
    Vendor,
    Warehouse,
)

ANOMALY_TYPES = (
    "global",
    "local",
    "duplicate",
    "split_below_threshold",
    "price_mismatch",
    "late_delivery",
    "ghost_vendor",
    "rate_card_overcharge",
    "negative_stock",
    "wrong_tax",
)


@dataclass
class PlantedAnomaly:
    anomaly_id: str
    anomaly_type: str
    domain: str
    table_name: str
    record_id: str
    expected_rule: str
    amount_at_risk: str
    currency: str
    description: str


def generate_synthetic_benchmark(
    db_url: str,
    seed: int = 42,
    org_id: str = "default",
    labels_out_path: str | Path | None = None,
) -> list[PlantedAnomaly]:
    """Create tables if needed, seed synthetic data + 10 anomaly types, and return labels."""
    rng = random.Random(seed)
    engine = create_engine(db_url, future=True)
    Base.metadata.create_all(engine)

    base_date = date(2026, 10, 1)
    labels: list[PlantedAnomaly] = []

    with Session(engine) as session:
        # Clear existing synthetic records for idempotent re-seeding
        for tbl in reversed(Base.metadata.sorted_tables):
            session.execute(tbl.delete())

        # 1. Master data: Vendors, Customers, Carriers, Warehouses, SKUs, RateCards
        vendors = [
            Vendor(
                id=f"VND-{i:03d}",
                org_id=org_id,
                name=f"Apex Industrial Supplies {i}",
                tax_id=f"27AABCA{1000 + i}A1Z5",
                bank_account=f"HDFC000{9000 + i}",
                country="IN",
                is_verified=True,
                status="active",
            )
            for i in range(1, 7)
        ]
        ghost_vendor = Vendor(
            id="VND-GHOST-999",
            org_id=org_id,
            name="Shadow Shell Logistics Pvt",
            tax_id="",
            bank_account="UNKNOWN-999",
            country="IN",
            is_verified=False,
            status="unverified",
        )
        session.add_all(vendors + [ghost_vendor])

        customers = [
            Customer(
                id=f"CUST-{i:03d}",
                org_id=org_id,
                name=f"Metro Retail Corp {i}",
                tax_id=f"29BBBCM{2000 + i}B1Z2",
                credit_limit=Decimal("500000.0000"),
                currency="INR",
            )
            for i in range(1, 5)
        ]
        session.add_all(customers)

        carriers = [
            Carrier(
                id="CAR-001",
                org_id=org_id,
                name="BlueDart Freight",
                mode="road",
                on_time_sla_days=4,
            ),
            Carrier(
                id="CAR-002",
                org_id=org_id,
                name="Delhivery Express",
                mode="air",
                on_time_sla_days=2,
            ),
        ]
        session.add_all(carriers)

        warehouses = [
            Warehouse(
                id="WH-MUM", org_id=org_id, name="Mumbai Central Hub", city="Mumbai", country="IN"
            ),
            Warehouse(id="WH-DEL", org_id=org_id, name="Delhi NCR Hub", city="Delhi", country="IN"),
        ]
        session.add_all(warehouses)

        skus = [
            SKU(
                id=f"SKU-{i:03d}",
                org_id=org_id,
                code=f"IND-{100 + i}",
                description=f"Industrial Component {i}",
                hsn_code="8481",
                expected_gst_rate=Decimal("0.1800"),
                unit_cost=Decimal("1000.0000"),
                currency="INR",
            )
            for i in range(1, 6)
        ]
        session.add_all(skus)

        rate_cards = [
            RateCard(
                id="RC-001",
                org_id=org_id,
                carrier_id="CAR-001",
                origin_city="Mumbai",
                dest_city="Delhi",
                rate_per_kg=Decimal("25.0000"),
                base_fee=Decimal("1500.0000"),
                currency="INR",
                effective_date=date(2026, 1, 1),
            ),
            RateCard(
                id="RC-002",
                org_id=org_id,
                carrier_id="CAR-002",
                origin_city="Delhi",
                dest_city="Mumbai",
                rate_per_kg=Decimal("40.0000"),
                base_fee=Decimal("2000.0000"),
                currency="INR",
                effective_date=date(2026, 1, 1),
            ),
        ]
        session.add_all(rate_cards)
        session.flush()

        # 2. Normal baseline transactions (PO -> GRN -> Invoice -> Payment -> GL -> Bank)
        for i in range(1, 21):
            po_date = base_date + timedelta(days=i)
            vnd = vendors[i % len(vendors)]
            sku = skus[i % len(skus)]
            qty = rng.randint(10, 30)
            unit_price = sku.unit_cost
            subtotal = (unit_price * Decimal(qty)).quantize(Decimal("0.0001"))
            tax = (subtotal * sku.expected_gst_rate).quantize(Decimal("0.0001"))
            total = subtotal + tax

            po_id = f"PO-{i:04d}"
            po = PurchaseOrder(
                id=po_id,
                org_id=org_id,
                po_number=f"PO-2026-{i:04d}",
                vendor_id=vnd.id,
                sku_id=sku.id,
                quantity=qty,
                unit_price=unit_price,
                total_amount=subtotal,
                currency="INR",
                order_date=po_date,
                status="approved",
            )
            grn = GoodsReceipt(
                id=f"GRN-{i:04d}",
                org_id=org_id,
                grn_number=f"GRN-2026-{i:04d}",
                po_id=po_id,
                warehouse_id="WH-MUM" if i % 2 == 0 else "WH-DEL",
                received_qty=qty,
                received_date=po_date + timedelta(days=2),
            )
            inv_id = f"INV-{i:04d}"
            inv = Invoice(
                id=inv_id,
                org_id=org_id,
                invoice_number=f"VINV-{2026000 + i}",
                vendor_id=vnd.id,
                po_id=po_id,
                sku_id=sku.id,
                billed_qty=qty,
                unit_price=unit_price,
                subtotal_amount=subtotal,
                tax_rate=sku.expected_gst_rate,
                tax_amount=tax,
                total_amount=total,
                currency="INR",
                invoice_date=po_date + timedelta(days=3),
                due_date=po_date + timedelta(days=33),
                status="paid",
            )
            ref = f"NEFT-{80000 + i}"
            pay = Payment(
                id=f"PAY-{i:04d}",
                org_id=org_id,
                invoice_id=inv_id,
                vendor_id=vnd.id,
                amount=total,
                currency="INR",
                payment_date=po_date + timedelta(days=10),
                reference_no=ref,
            )
            bank_txn = BankTransaction(
                id=f"BNK-{i:04d}",
                org_id=org_id,
                bank_account="CORP-MAIN-01",
                txn_date=po_date + timedelta(days=10),
                amount=total,
                currency="INR",
                direction="debit",
                reference_no=ref,
                description=f"Vendor payment {vnd.name}",
                reconciled=True,
            )
            # Balanced double-entry GL lines
            gl_dr = GeneralLedgerEntry(
                id=f"GL-DR-{i:04d}",
                org_id=org_id,
                journal_id=f"JRN-{i:04d}",
                account_code="5010",
                account_name="Inventory Purchases",
                debit_amount=total,
                credit_amount=Decimal("0"),
                currency="INR",
                posting_date=po_date + timedelta(days=3),
                posted_by="erp_sync",
                description=f"Purchase {inv.invoice_number}",
            )
            gl_cr = GeneralLedgerEntry(
                id=f"GL-CR-{i:04d}",
                org_id=org_id,
                journal_id=f"JRN-{i:04d}",
                account_code="2010",
                account_name="Accounts Payable",
                debit_amount=Decimal("0"),
                credit_amount=total,
                currency="INR",
                posting_date=po_date + timedelta(days=3),
                posted_by="erp_sync",
                description=f"AP accrual {inv.invoice_number}",
            )
            session.add_all([po, grn, inv, pay, bank_txn, gl_dr, gl_cr])

            # Normal on-time shipment aligned with rate card RC-001 (1500 + 500*25 = 14000)
            ship_date = po_date + timedelta(days=1)
            ship_id = f"SHP-{i:04d}"
            ship = Shipment(
                id=ship_id,
                org_id=org_id,
                tracking_no=f"TRK-2026-{i:04d}",
                carrier_id="CAR-001",
                po_id=po_id,
                origin_city="Mumbai",
                dest_city="Delhi",
                weight_kg=Decimal("500.000"),
                freight_billed=Decimal("14000.0000"),
                currency="INR",
                incoterm="DDP",
                ship_date=ship_date,
                promised_date=ship_date + timedelta(days=4),
                actual_delivery_date=ship_date + timedelta(days=3),
                demurrage_days=0,
                status="delivered",
            )
            evt = ShipmentEvent(
                id=f"EVT-{i:04d}",
                shipment_id=ship_id,
                event_type="delivered",
                location="Delhi",
                event_time=datetime(
                    ship_date.year, ship_date.month, ship_date.day, 14, 0, tzinfo=UTC
                )
                + timedelta(days=3),
                notes="Signed POD",
            )
            session.add_all([ship, evt])

        # Normal inventory balances
        for idx, sku in enumerate(skus, start=1):
            session.add(
                Inventory(
                    id=f"INVN-{idx:03d}",
                    org_id=org_id,
                    warehouse_id="WH-MUM",
                    sku_id=sku.id,
                    quantity_on_hand=120 + idx * 10,
                    reorder_point=40,
                    safety_stock=20,
                    as_of_date=base_date + timedelta(days=25),
                )
            )

        # 3. Plant 10 Labeled Anomalies
        # (1) global outlier GL
        session.add_all(
            [
                GeneralLedgerEntry(
                    id="GL-ANOM-GLOBAL-DR",
                    org_id=org_id,
                    journal_id="JRN-ANOM-01",
                    account_code="6990",
                    account_name="Miscellaneous Expense",
                    debit_amount=Decimal("4850000.0000"),
                    credit_amount=Decimal("0"),
                    currency="INR",
                    posting_date=date(2026, 10, 25),
                    posted_by="manual_user",
                    description="Unexplained executive adjustment",
                ),
                GeneralLedgerEntry(
                    id="GL-ANOM-GLOBAL-CR",
                    org_id=org_id,
                    journal_id="JRN-ANOM-01",
                    account_code="1010",
                    account_name="Cash & Bank",
                    debit_amount=Decimal("0"),
                    credit_amount=Decimal("4850000.0000"),
                    currency="INR",
                    posting_date=date(2026, 10, 25),
                    posted_by="manual_user",
                    description="Unexplained cash credit",
                ),
            ]
        )
        labels.append(
            PlantedAnomaly(
                anomaly_id="ANOM-01",
                anomaly_type="global",
                domain="finance",
                table_name="general_ledger_entries",
                record_id="GL-ANOM-GLOBAL-DR",
                expected_rule="GL_GLOBAL_OUTLIER",
                amount_at_risk="4850000.0000",
                currency="INR",
                description="Extreme global outlier GL posting of INR 4,850,000",
            )
        )

        # (2) local outlier for VND-001
        session.add(
            Invoice(
                id="INV-ANOM-LOCAL",
                org_id=org_id,
                invoice_number="VINV-LOCAL-901",
                vendor_id="VND-001",
                po_id="PO-0001",
                sku_id="SKU-001",
                billed_qty=250,
                unit_price=Decimal("1000.0000"),
                subtotal_amount=Decimal("250000.0000"),
                tax_rate=Decimal("0.1800"),
                tax_amount=Decimal("45000.0000"),
                total_amount=Decimal("295000.0000"),
                currency="INR",
                invoice_date=date(2026, 10, 22),
                due_date=date(2026, 11, 21),
                status="open",
            )
        )
        labels.append(
            PlantedAnomaly(
                anomaly_id="ANOM-02",
                anomaly_type="local",
                domain="finance",
                table_name="invoices",
                record_id="INV-ANOM-LOCAL",
                expected_rule="VENDOR_LOCAL_OUTLIER",
                amount_at_risk="295000.0000",
                currency="INR",
                description="Invoice 10x above vendor VND-001 historical median",
            )
        )

        # (3) duplicate invoice
        session.add(
            Invoice(
                id="INV-ANOM-DUP",
                org_id=org_id,
                invoice_number="VINV-2026002",
                vendor_id="VND-003",
                po_id="PO-0002",
                sku_id="SKU-003",
                billed_qty=20,
                unit_price=Decimal("1000.0000"),
                subtotal_amount=Decimal("20000.0000"),
                tax_rate=Decimal("0.1800"),
                tax_amount=Decimal("3600.0000"),
                total_amount=Decimal("23600.0000"),
                currency="INR",
                invoice_date=base_date + timedelta(days=5),
                due_date=base_date + timedelta(days=35),
                status="open",
            )
        )
        labels.append(
            PlantedAnomaly(
                anomaly_id="ANOM-03",
                anomaly_type="duplicate",
                domain="finance",
                table_name="invoices",
                record_id="INV-ANOM-DUP",
                expected_rule="DUPLICATE_INVOICE",
                amount_at_risk="23600.0000",
                currency="INR",
                description="Duplicate invoice number VINV-2026002 for vendor VND-003",
            )
        )

        # (4) split_below_threshold (two same-day invoices < 50,000 approval limit)
        session.add_all(
            [
                Invoice(
                    id="INV-ANOM-SPLIT-1",
                    org_id=org_id,
                    invoice_number="VINV-SPLIT-1",
                    vendor_id="VND-002",
                    subtotal_amount=Decimal("41864.4068"),
                    tax_rate=Decimal("0.1800"),
                    tax_amount=Decimal("7535.5932"),
                    total_amount=Decimal("49400.0000"),
                    currency="INR",
                    invoice_date=date(2026, 10, 24),
                    due_date=date(2026, 11, 23),
                    status="open",
                ),
                Invoice(
                    id="INV-ANOM-SPLIT-2",
                    org_id=org_id,
                    invoice_number="VINV-SPLIT-2",
                    vendor_id="VND-002",
                    subtotal_amount=Decimal("41694.9153"),
                    tax_rate=Decimal("0.1800"),
                    tax_amount=Decimal("7505.0847"),
                    total_amount=Decimal("49200.0000"),
                    currency="INR",
                    invoice_date=date(2026, 10, 24),
                    due_date=date(2026, 11, 23),
                    status="open",
                ),
            ]
        )
        labels.append(
            PlantedAnomaly(
                anomaly_id="ANOM-04",
                anomaly_type="split_below_threshold",
                domain="finance",
                table_name="invoices",
                record_id="INV-ANOM-SPLIT-1,INV-ANOM-SPLIT-2",
                expected_rule="SPLIT_INVOICE_THRESHOLD",
                amount_at_risk="98600.0000",
                currency="INR",
                description="Two same-day invoices to VND-002 just below 50,000 threshold",
            )
        )

        # (5) price_mismatch (billed unit price 1450 vs PO 1000)
        session.add(
            Invoice(
                id="INV-ANOM-PRICE",
                org_id=org_id,
                invoice_number="VINV-PRICE-905",
                vendor_id="VND-004",
                po_id="PO-0003",
                sku_id="SKU-004",
                billed_qty=10,
                unit_price=Decimal("1450.0000"),
                subtotal_amount=Decimal("14500.0000"),
                tax_rate=Decimal("0.1800"),
                tax_amount=Decimal("2610.0000"),
                total_amount=Decimal("17110.0000"),
                currency="INR",
                invoice_date=date(2026, 10, 26),
                due_date=date(2026, 11, 25),
                status="open",
            )
        )
        labels.append(
            PlantedAnomaly(
                anomaly_id="ANOM-05",
                anomaly_type="price_mismatch",
                domain="finance",
                table_name="invoices",
                record_id="INV-ANOM-PRICE",
                expected_rule="THREE_WAY_MATCH_PRICE",
                amount_at_risk="4500.0000",
                currency="INR",
                description="Invoice unit price 1450 exceeds PO-0003 unit price 1000",
            )
        )

        # (6) late_delivery
        session.add(
            Shipment(
                id="SHP-ANOM-LATE",
                org_id=org_id,
                tracking_no="TRK-ANOM-LATE",
                carrier_id="CAR-001",
                po_id="PO-0004",
                origin_city="Mumbai",
                dest_city="Delhi",
                weight_kg=Decimal("500.000"),
                freight_billed=Decimal("14000.0000"),
                currency="INR",
                incoterm="DDP",
                ship_date=date(2026, 10, 10),
                promised_date=date(2026, 10, 14),
                actual_delivery_date=date(2026, 10, 20),
                demurrage_days=3,
                status="delivered",
            )
        )
        labels.append(
            PlantedAnomaly(
                anomaly_id="ANOM-06",
                anomaly_type="late_delivery",
                domain="logistics",
                table_name="shipments",
                record_id="SHP-ANOM-LATE",
                expected_rule="OTIF_SLA_BREACH",
                amount_at_risk="0.0000",
                currency="INR",
                description="Shipment delivered 6 days past promised ETA with 3 demurrage days",
            )
        )

        # (7) ghost_vendor
        session.add(
            Invoice(
                id="INV-ANOM-GHOST",
                org_id=org_id,
                invoice_number="VINV-GHOST-77",
                vendor_id="VND-GHOST-999",
                subtotal_amount=Decimal("65000.0000"),
                tax_rate=Decimal("0.1800"),
                tax_amount=Decimal("11700.0000"),
                total_amount=Decimal("76700.0000"),
                currency="INR",
                invoice_date=date(2026, 10, 27),
                due_date=date(2026, 11, 26),
                status="paid",
            )
        )
        labels.append(
            PlantedAnomaly(
                anomaly_id="ANOM-07",
                anomaly_type="ghost_vendor",
                domain="finance",
                table_name="invoices",
                record_id="INV-ANOM-GHOST",
                expected_rule="GHOST_VENDOR_CHECK",
                amount_at_risk="76700.0000",
                currency="INR",
                description="Invoice paid to unverified vendor VND-GHOST-999 with missing tax_id",
            )
        )

        # (8) rate_card_overcharge
        session.add(
            Shipment(
                id="SHP-ANOM-RATE",
                org_id=org_id,
                tracking_no="TRK-ANOM-RATE",
                carrier_id="CAR-001",
                po_id="PO-0005",
                origin_city="Mumbai",
                dest_city="Delhi",
                weight_kg=Decimal("500.000"),
                freight_billed=Decimal("38500.0000"),
                currency="INR",
                incoterm="DDP",
                ship_date=date(2026, 10, 12),
                promised_date=date(2026, 10, 16),
                actual_delivery_date=date(2026, 10, 15),
                demurrage_days=0,
                status="delivered",
            )
        )
        labels.append(
            PlantedAnomaly(
                anomaly_id="ANOM-08",
                anomaly_type="rate_card_overcharge",
                domain="logistics",
                table_name="shipments",
                record_id="SHP-ANOM-RATE",
                expected_rule="FREIGHT_RATE_CARD_MATCH",
                amount_at_risk="24500.0000",
                currency="INR",
                description="Freight billed 38,500 vs contracted rate card 14,000",
            )
        )

        # (9) negative_stock
        session.add(
            Inventory(
                id="INVN-ANOM-NEG",
                org_id=org_id,
                warehouse_id="WH-DEL",
                sku_id="SKU-002",
                quantity_on_hand=-18,
                reorder_point=40,
                safety_stock=20,
                as_of_date=date(2026, 10, 26),
            )
        )
        labels.append(
            PlantedAnomaly(
                anomaly_id="ANOM-09",
                anomaly_type="negative_stock",
                domain="logistics",
                table_name="inventory",
                record_id="INVN-ANOM-NEG",
                expected_rule="NEGATIVE_STOCK_CHECK",
                amount_at_risk="18000.0000",
                currency="INR",
                description="Negative inventory balance (-18 units) for SKU-002 at WH-DEL",
            )
        )

        # (10) wrong_tax (28% charged on 18% SKU)
        session.add(
            Invoice(
                id="INV-ANOM-TAX",
                org_id=org_id,
                invoice_number="VINV-TAX-910",
                vendor_id="VND-005",
                po_id="PO-0006",
                sku_id="SKU-001",
                billed_qty=10,
                unit_price=Decimal("1000.0000"),
                subtotal_amount=Decimal("10000.0000"),
                tax_rate=Decimal("0.2800"),
                tax_amount=Decimal("2800.0000"),
                total_amount=Decimal("12800.0000"),
                currency="INR",
                invoice_date=date(2026, 10, 28),
                due_date=date(2026, 11, 27),
                status="open",
            )
        )
        labels.append(
            PlantedAnomaly(
                anomaly_id="ANOM-10",
                anomaly_type="wrong_tax",
                domain="finance",
                table_name="invoices",
                record_id="INV-ANOM-TAX",
                expected_rule="GST_RATE_VALIDATION",
                amount_at_risk="1000.0000",
                currency="INR",
                description="Invoice charged 28% GST instead of 18% expected for SKU-001",
            )
        )

        session.commit()

    if labels_out_path is not None:
        out = Path(labels_out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "seed": seed,
            "org_id": org_id,
            "anomaly_count": len(labels),
            "labels": [asdict(lbl) for lbl in labels],
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return labels
