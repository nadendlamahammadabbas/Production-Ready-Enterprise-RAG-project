"""
Deterministic logistics, rate-card reconciliation, inventory, and demand
forecasting engine.

All monetary calculations use `Decimal`. Outputs are decision-support flags
(`flag_for_human_review`), never autonomous operational actions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from sqlalchemy.orm import Session

from src.analytics.findings import AuditFinding, load_audit_rules, make_finding_id
from src.storage.models import SKU, Inventory, RateCard, Shipment


def _d(val: Any) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


def _q2(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


@dataclass
class ForecastBacktestResult:
    best_method: str
    baseline_mae: float
    baseline_mape: float
    exp_smoothing_mae: float
    exp_smoothing_mape: float
    forecasts: list[Decimal]


@dataclass
class LogisticsReport:
    org_id: str
    rule_version: str
    otif_rate: float
    avg_transit_days: float
    total_demurrage_days: int
    total_demurrage_exposure: Decimal
    findings: list[AuditFinding] = field(default_factory=list)

    def total_amount_at_risk(self) -> Decimal:
        return sum((f.amount_at_risk for f in self.findings), Decimal("0.00"))


def compute_safety_stock_and_rop(
    avg_daily_demand: float,
    demand_std_dev: float,
    lead_time_days: int,
    service_z: float = 1.65,
) -> tuple[int, int]:
    """Deterministic safety stock and reorder point (95% service level default)."""
    safety_stock = math.ceil(service_z * demand_std_dev * math.sqrt(max(1, lead_time_days)))
    reorder_point = math.ceil(avg_daily_demand * max(1, lead_time_days)) + safety_stock
    return safety_stock, reorder_point


def forecast_demand_with_backtest(
    series: list[Decimal],
    horizon: int = 4,
    alpha: float = 0.4,
    ma_window: int = 3,
) -> ForecastBacktestResult:
    """
    Compare 3-period Moving Average baseline against Simple Exponential Smoothing
    using walk-forward one-step-ahead backtesting on the held-out tail.
    """
    if len(series) < 4:
        last_val = _q2(series[-1]) if series else Decimal("0.00")
        return ForecastBacktestResult(
            best_method="moving_average",
            baseline_mae=0.0,
            baseline_mape=0.0,
            exp_smoothing_mae=0.0,
            exp_smoothing_mape=0.0,
            forecasts=[last_val for _ in range(horizon)],
        )

    vals = [float(x) for x in series]
    test_len = max(2, min(4, len(vals) // 3))
    split = len(vals) - test_len

    ma_errors: list[float] = []
    ma_ape: list[float] = []
    es_errors: list[float] = []
    es_ape: list[float] = []

    for idx in range(split, len(vals)):
        hist = vals[:idx]
        actual = vals[idx]

        # Moving average baseline
        ma_pred = sum(hist[-ma_window:]) / min(len(hist), ma_window)
        ma_errors.append(abs(actual - ma_pred))
        if actual != 0:
            ma_ape.append(abs(actual - ma_pred) / abs(actual))

        # Exponential smoothing
        level = hist[0]
        for v in hist[1:]:
            level = alpha * v + (1.0 - alpha) * level
        es_pred = level
        es_errors.append(abs(actual - es_pred))
        if actual != 0:
            es_ape.append(abs(actual - es_pred) / abs(actual))

    baseline_mae = round(sum(ma_errors) / len(ma_errors), 4)
    baseline_mape = round((sum(ma_ape) / len(ma_ape)) * 100, 2) if ma_ape else 0.0
    es_mae = round(sum(es_errors) / len(es_errors), 4)
    es_mape = round((sum(es_ape) / len(es_ape)) * 100, 2) if es_ape else 0.0

    best_method = "exponential_smoothing" if es_mae <= baseline_mae else "moving_average"
    if best_method == "exponential_smoothing":
        level = vals[0]
        for v in vals[1:]:
            level = alpha * v + (1.0 - alpha) * level
        next_val = _q2(Decimal(str(level)))
    else:
        next_val = _q2(Decimal(str(sum(vals[-ma_window:]) / min(len(vals), ma_window))))

    return ForecastBacktestResult(
        best_method=best_method,
        baseline_mae=baseline_mae,
        baseline_mape=baseline_mape,
        exp_smoothing_mae=es_mae,
        exp_smoothing_mape=es_mape,
        forecasts=[next_val for _ in range(horizon)],
    )


class LogisticsEngine:
    """Runs deterministic OTIF, freight rate-card, demurrage, and inventory checks."""

    def __init__(self, rules: dict[str, Any] | None = None) -> None:
        self.rules = rules or load_audit_rules()
        self.rule_version = str(self.rules.get("version", "2026.1"))

    def check_otif_and_delays(
        self, session: Session, org_id: str = "default"
    ) -> tuple[list[AuditFinding], float, float, int, Decimal]:
        findings: list[AuditFinding] = []
        shipments = session.query(Shipment).filter(Shipment.org_id == org_id).all()
        demurrage_rate = _d(self.rules["logistics"]["demurrage_daily_rate_inr"])

        delivered = [s for s in shipments if s.actual_delivery_date is not None]
        on_time_count = 0
        transit_days_list: list[int] = []
        total_demurrage_days = 0
        total_demurrage_cost = Decimal("0.00")

        for s in shipments:
            demurrage_days = max(0, int(s.demurrage_days or 0))
            total_demurrage_days += demurrage_days
            demurrage_cost = _q2(Decimal(demurrage_days) * demurrage_rate)
            total_demurrage_cost += demurrage_cost

            is_late = False
            delay_days = 0
            if s.actual_delivery_date is not None:
                transit = max(0, (s.actual_delivery_date - s.ship_date).days)
                transit_days_list.append(transit)
                delay_days = (s.actual_delivery_date - s.promised_date).days
                if delay_days <= 0:
                    on_time_count += 1
                else:
                    is_late = True

            if is_late or demurrage_days > 0:
                findings.append(
                    AuditFinding(
                        id=make_finding_id("LOG"),
                        domain="logistics",
                        anomaly_type="late_delivery",
                        severity="high" if (delay_days >= 3 or demurrage_days > 0) else "medium",
                        rule="OTIF_SLA_BREACH",
                        record_id=s.id,
                        title=f"Shipment {s.tracking_no} delayed {max(0, delay_days)}d (demurrage {demurrage_days}d)",
                        evidence={
                            "shipment_id": s.id,
                            "carrier_id": s.carrier_id,
                            "promised_date": s.promised_date.isoformat(),
                            "actual_delivery_date": (
                                s.actual_delivery_date.isoformat()
                                if s.actual_delivery_date
                                else None
                            ),
                            "delay_days": max(0, delay_days),
                            "demurrage_days": demurrage_days,
                            "demurrage_exposure": str(demurrage_cost),
                        },
                        amount_at_risk=demurrage_cost,
                        currency=s.currency,
                        as_of_date=s.actual_delivery_date or s.promised_date,
                        next_step="Review carrier SLA penalty and port/warehouse detention causes.",
                        rule_version=self.rule_version,
                    )
                )

        otif_rate = round(on_time_count / len(delivered), 4) if delivered else 1.0
        avg_transit = (
            round(sum(transit_days_list) / len(transit_days_list), 2) if transit_days_list else 0.0
        )
        return findings, otif_rate, avg_transit, total_demurrage_days, _q2(total_demurrage_cost)

    def check_freight_rate_cards(
        self, session: Session, org_id: str = "default"
    ) -> list[AuditFinding]:
        findings: list[AuditFinding] = []
        tol = _d(self.rules["logistics"]["rate_card_tolerance_pct"])
        rate_cards = session.query(RateCard).filter(RateCard.org_id == org_id).all()
        rc_map: dict[tuple[str, str, str], RateCard] = {
            (rc.carrier_id, rc.origin_city.strip().lower(), rc.dest_city.strip().lower()): rc
            for rc in rate_cards
        }

        shipments = session.query(Shipment).filter(Shipment.org_id == org_id).all()
        for s in shipments:
            key = (
                s.carrier_id,
                s.origin_city.strip().lower(),
                s.dest_city.strip().lower(),
            )
            rc = rc_map.get(key)
            if rc is None:
                continue
            expected = _q2(_d(rc.base_fee) + (_d(s.weight_kg) * _d(rc.rate_per_kg)))
            billed = _q2(_d(s.freight_billed))
            if expected > Decimal("0") and billed > expected * (Decimal("1") + tol):
                overcharge = _q2(billed - expected)
                findings.append(
                    AuditFinding(
                        id=make_finding_id("LOG"),
                        domain="logistics",
                        anomaly_type="rate_card_overcharge",
                        severity="high",
                        rule="FREIGHT_RATE_CARD_MATCH",
                        record_id=s.id,
                        title=f"Shipment {s.tracking_no} billed {billed} vs rate-card {expected}",
                        evidence={
                            "shipment_id": s.id,
                            "rate_card_id": rc.id,
                            "weight_kg": str(_d(s.weight_kg)),
                            "expected_freight": str(expected),
                            "freight_billed": str(billed),
                            "overcharge": str(overcharge),
                        },
                        amount_at_risk=overcharge,
                        currency=s.currency,
                        as_of_date=s.ship_date,
                        next_step="Dispute excess freight charge with carrier against rate card.",
                        rule_version=self.rule_version,
                    )
                )
        return findings

    def check_inventory_health(
        self, session: Session, org_id: str = "default"
    ) -> list[AuditFinding]:
        findings: list[AuditFinding] = []
        skus = {s.id: s for s in session.query(SKU).filter(SKU.org_id == org_id).all()}
        inv_rows = session.query(Inventory).filter(Inventory.org_id == org_id).all()

        for inv in inv_rows:
            sku = skus.get(inv.sku_id)
            unit_cost = _d(sku.unit_cost) if sku else Decimal("0.00")
            currency = sku.currency if sku else "INR"
            sku_code = sku.code if sku else inv.sku_id

            if inv.quantity_on_hand < 0:
                risk = _q2(Decimal(abs(inv.quantity_on_hand)) * unit_cost)
                findings.append(
                    AuditFinding(
                        id=make_finding_id("LOG"),
                        domain="logistics",
                        anomaly_type="negative_stock",
                        severity="critical",
                        rule="NEGATIVE_STOCK_CHECK",
                        record_id=inv.id,
                        title=f"Negative inventory ({inv.quantity_on_hand}) for {sku_code} at {inv.warehouse_id}",
                        evidence={
                            "inventory_id": inv.id,
                            "sku_id": inv.sku_id,
                            "warehouse_id": inv.warehouse_id,
                            "quantity_on_hand": inv.quantity_on_hand,
                        },
                        amount_at_risk=risk,
                        currency=currency,
                        as_of_date=inv.as_of_date,
                        next_step="Conduct cycle count and reconcile unposted GRNs/issues.",
                        rule_version=self.rule_version,
                    )
                )
            elif inv.quantity_on_hand <= inv.safety_stock:
                findings.append(
                    AuditFinding(
                        id=make_finding_id("LOG"),
                        domain="logistics",
                        anomaly_type="stockout_risk",
                        severity="medium",
                        rule="STOCKOUT_RISK",
                        record_id=inv.id,
                        title=f"Stockout risk for {sku_code} at {inv.warehouse_id} ({inv.quantity_on_hand} <= safety {inv.safety_stock})",
                        evidence={
                            "inventory_id": inv.id,
                            "quantity_on_hand": inv.quantity_on_hand,
                            "safety_stock": inv.safety_stock,
                            "reorder_point": inv.reorder_point,
                        },
                        amount_at_risk=Decimal("0.00"),
                        currency=currency,
                        as_of_date=inv.as_of_date,
                        next_step="Trigger replenishment PO before stockout.",
                        rule_version=self.rule_version,
                    )
                )
        return findings

    def run_all_logistics_checks(
        self, session: Session, org_id: str = "default"
    ) -> LogisticsReport:
        otif_findings, otif_rate, avg_transit, demurrage_days, demurrage_cost = (
            self.check_otif_and_delays(session, org_id=org_id)
        )
        rate_findings = self.check_freight_rate_cards(session, org_id=org_id)
        inv_findings = self.check_inventory_health(session, org_id=org_id)

        return LogisticsReport(
            org_id=org_id,
            rule_version=self.rule_version,
            otif_rate=otif_rate,
            avg_transit_days=avg_transit,
            total_demurrage_days=demurrage_days,
            total_demurrage_exposure=demurrage_cost,
            findings=otif_findings + rate_findings + inv_findings,
        )
