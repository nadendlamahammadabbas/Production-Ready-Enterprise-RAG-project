"""
Deterministic financial audit engine.

Every calculation uses `Decimal` for monetary precision. Outputs are
decision-support flags (`flag_for_human_review`), never audit opinions.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from difflib import SequenceMatcher
from typing import Any

from sqlalchemy.orm import Session

from src.analytics.findings import AuditFinding, load_audit_rules, make_finding_id
from src.storage.models import (
    SKU,
    BankTransaction,
    GeneralLedgerEntry,
    GoodsReceipt,
    Invoice,
    Payment,
    PurchaseOrder,
    Vendor,
)

BENFORD_EXPECTED = {
    1: 0.30103,
    2: 0.17609,
    3: 0.12494,
    4: 0.09691,
    5: 0.07918,
    6: 0.06695,
    7: 0.05799,
    8: 0.05115,
    9: 0.04576,
}


def _d(val: Any) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


def _q2(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _first_nonzero_digit(val: Decimal) -> int | None:
    s = f"{abs(val):.4f}".lstrip("0").lstrip(".")
    for ch in s:
        if ch.isdigit() and ch != "0":
            return int(ch)
    return None


@dataclass
class AuditReport:
    org_id: str
    rule_version: str
    findings: list[AuditFinding] = field(default_factory=list)
    ap_aging: dict[str, dict[str, Decimal]] = field(default_factory=dict)
    benford_stats: dict[str, Any] = field(default_factory=dict)
    bank_reconciliation: dict[str, Any] = field(default_factory=dict)

    def total_amount_at_risk(self) -> Decimal:
        return sum((f.amount_at_risk for f in self.findings), Decimal("0.00"))


class FinancialAuditEngine:
    """Runs deterministic procure-to-pay, GL, tax, and vendor-master checks."""

    def __init__(self, rules: dict[str, Any] | None = None) -> None:
        self.rules = rules or load_audit_rules()
        self.rule_version = str(self.rules.get("version", "2026.1"))

    def check_three_way_match(
        self, session: Session, org_id: str = "default"
    ) -> list[AuditFinding]:
        findings: list[AuditFinding] = []
        tol_price = _d(self.rules["three_way_match"]["price_tolerance_pct"])
        tol_qty = _d(self.rules["three_way_match"]["qty_tolerance_pct"])

        pos = {
            p.id: p
            for p in session.query(PurchaseOrder).filter(PurchaseOrder.org_id == org_id).all()
        }
        grn_by_po: dict[str, int] = defaultdict(int)
        for g in session.query(GoodsReceipt).filter(GoodsReceipt.org_id == org_id).all():
            grn_by_po[g.po_id] += int(g.received_qty)

        invoices = session.query(Invoice).filter(Invoice.org_id == org_id).all()
        for inv in invoices:
            if not inv.po_id or inv.po_id not in pos:
                continue
            po = pos[inv.po_id]
            po_price = _d(po.unit_price)
            inv_price = _d(inv.unit_price)
            if po_price > Decimal("0") and inv_price > Decimal("0"):
                price_diff = inv_price - po_price
                if price_diff > po_price * tol_price:
                    risk = _q2(price_diff * Decimal(inv.billed_qty))
                    findings.append(
                        AuditFinding(
                            id=make_finding_id("AUD"),
                            domain="finance",
                            anomaly_type="price_mismatch",
                            severity="high",
                            rule="THREE_WAY_MATCH_PRICE",
                            record_id=inv.id,
                            title=f"Invoice {inv.invoice_number} unit price ({inv_price}) exceeds PO {po.po_number} ({po_price})",
                            evidence={
                                "invoice_id": inv.id,
                                "po_id": po.id,
                                "po_unit_price": str(po_price),
                                "invoice_unit_price": str(inv_price),
                                "billed_qty": inv.billed_qty,
                            },
                            amount_at_risk=risk,
                            currency=inv.currency,
                            as_of_date=inv.invoice_date,
                            next_step="Verify price amendment or issue debit note to vendor.",
                            rule_version=self.rule_version,
                        )
                    )

            received = grn_by_po.get(po.id, 0)
            if received > 0 and Decimal(inv.billed_qty) > Decimal(received) * (
                Decimal("1") + tol_qty
            ):
                qty_diff = inv.billed_qty - received
                risk = _q2(Decimal(qty_diff) * inv_price)
                findings.append(
                    AuditFinding(
                        id=make_finding_id("AUD"),
                        domain="finance",
                        anomaly_type="qty_mismatch",
                        severity="high",
                        rule="THREE_WAY_MATCH_QTY",
                        record_id=inv.id,
                        title=f"Invoice {inv.invoice_number} billed qty ({inv.billed_qty}) exceeds GRN received qty ({received})",
                        evidence={
                            "invoice_id": inv.id,
                            "po_id": po.id,
                            "billed_qty": inv.billed_qty,
                            "received_qty": received,
                        },
                        amount_at_risk=risk,
                        currency=inv.currency,
                        as_of_date=inv.invoice_date,
                        next_step="Reconcile warehouse GRN against vendor delivery challan.",
                        rule_version=self.rule_version,
                    )
                )
        return findings

    def check_duplicate_invoices(
        self, session: Session, org_id: str = "default"
    ) -> list[AuditFinding]:
        findings: list[AuditFinding] = []
        invoices = (
            session.query(Invoice)
            .filter(Invoice.org_id == org_id)
            .order_by(Invoice.invoice_date.asc(), Invoice.id.asc())
            .all()
        )
        seen_exact: dict[tuple[str, str], Invoice] = {}
        flagged_ids: set[str] = set()

        for inv in invoices:
            key = (inv.vendor_id, inv.invoice_number.strip().upper())
            if key in seen_exact:
                orig = seen_exact[key]
                flagged_ids.add(inv.id)
                findings.append(
                    AuditFinding(
                        id=make_finding_id("AUD"),
                        domain="finance",
                        anomaly_type="duplicate",
                        severity="critical",
                        rule="DUPLICATE_INVOICE",
                        record_id=inv.id,
                        title=f"Exact duplicate invoice {inv.invoice_number} for vendor {inv.vendor_id}",
                        evidence={
                            "duplicate_invoice_id": inv.id,
                            "original_invoice_id": orig.id,
                            "invoice_number": inv.invoice_number,
                            "match_type": "exact",
                        },
                        amount_at_risk=_q2(_d(inv.total_amount)),
                        currency=inv.currency,
                        as_of_date=inv.invoice_date,
                        next_step="Place payment hold and verify if duplicate submission.",
                        rule_version=self.rule_version,
                    )
                )
            else:
                seen_exact[key] = inv

        # Fuzzy duplicate check: same vendor, same total_amount, date within 3 days, similar invoice_number
        by_vendor: dict[str, list[Invoice]] = defaultdict(list)
        for inv in invoices:
            by_vendor[inv.vendor_id].append(inv)
        for vendor_id, v_invs in by_vendor.items():
            for i in range(len(v_invs)):
                for j in range(i + 1, len(v_invs)):
                    a, b = v_invs[i], v_invs[j]
                    if b.id in flagged_ids:
                        continue
                    if _d(a.total_amount) != _d(b.total_amount):
                        continue
                    if abs((b.invoice_date - a.invoice_date).days) > 3:
                        continue
                    ratio = SequenceMatcher(
                        None, a.invoice_number.upper(), b.invoice_number.upper()
                    ).ratio()
                    if ratio >= 0.85:
                        flagged_ids.add(b.id)
                        findings.append(
                            AuditFinding(
                                id=make_finding_id("AUD"),
                                domain="finance",
                                anomaly_type="duplicate",
                                severity="high",
                                rule="DUPLICATE_INVOICE",
                                record_id=b.id,
                                title=f"Fuzzy duplicate invoice {b.invoice_number} vs {a.invoice_number} ({vendor_id})",
                                evidence={
                                    "duplicate_invoice_id": b.id,
                                    "original_invoice_id": a.id,
                                    "similarity": round(ratio, 3),
                                    "match_type": "fuzzy",
                                },
                                amount_at_risk=_q2(_d(b.total_amount)),
                                currency=b.currency,
                                as_of_date=b.invoice_date,
                                next_step="Verify whether both invoices correspond to distinct deliveries.",
                                rule_version=self.rule_version,
                            )
                        )
        return findings

    def check_split_invoices(self, session: Session, org_id: str = "default") -> list[AuditFinding]:
        findings: list[AuditFinding] = []
        threshold = _d(self.rules["split_invoice"]["approval_threshold"])
        invoices = session.query(Invoice).filter(Invoice.org_id == org_id).all()

        groups: dict[tuple[str, date], list[Invoice]] = defaultdict(list)
        for inv in invoices:
            if Decimal("0") < _d(inv.total_amount) < threshold:
                groups[(inv.vendor_id, inv.invoice_date)].append(inv)

        for (vendor_id, inv_date), group in groups.items():
            if len(group) < 2:
                continue
            combined = sum((_d(i.total_amount) for i in group), Decimal("0"))
            if combined > threshold:
                ids = sorted(i.id for i in group)
                findings.append(
                    AuditFinding(
                        id=make_finding_id("AUD"),
                        domain="finance",
                        anomaly_type="split_below_threshold",
                        severity="high",
                        rule="SPLIT_INVOICE_THRESHOLD",
                        record_id=",".join(ids),
                        title=f"{len(group)} same-day invoices to {vendor_id} each below {threshold} sum to {_q2(combined)}",
                        evidence={
                            "vendor_id": vendor_id,
                            "invoice_date": inv_date.isoformat(),
                            "invoice_ids": ids,
                            "threshold": str(threshold),
                            "combined_amount": str(_q2(combined)),
                        },
                        amount_at_risk=_q2(combined),
                        currency=group[0].currency,
                        as_of_date=inv_date,
                        next_step="Escalate for Delegation-of-Authority split-PO/invoice review.",
                        rule_version=self.rule_version,
                    )
                )
        return findings

    def check_vendor_master(self, session: Session, org_id: str = "default") -> list[AuditFinding]:
        findings: list[AuditFinding] = []
        vendors = {v.id: v for v in session.query(Vendor).filter(Vendor.org_id == org_id).all()}
        invoices = session.query(Invoice).filter(Invoice.org_id == org_id).all()

        bank_to_vendors: dict[str, list[Vendor]] = defaultdict(list)
        for v in vendors.values():
            if v.bank_account.strip():
                bank_to_vendors[v.bank_account.strip()].append(v)

        for bank_acct, v_list in bank_to_vendors.items():
            if len(v_list) > 1:
                findings.append(
                    AuditFinding(
                        id=make_finding_id("AUD"),
                        domain="finance",
                        anomaly_type="duplicate_bank_account",
                        severity="high",
                        rule="DUPLICATE_VENDOR_BANK",
                        record_id=",".join(sorted(v.id for v in v_list)),
                        title=f"Bank account {bank_acct} shared across {len(v_list)} vendors",
                        evidence={"bank_account": bank_acct, "vendor_ids": [v.id for v in v_list]},
                        amount_at_risk=Decimal("0.00"),
                        next_step="Verify beneficial ownership and vendor master controls.",
                        rule_version=self.rule_version,
                    )
                )

        for inv in invoices:
            vendor_row: Vendor | None = vendors.get(inv.vendor_id)
            if (
                vendor_row is None
                or (not vendor_row.is_verified)
                or (not vendor_row.tax_id.strip())
            ):
                findings.append(
                    AuditFinding(
                        id=make_finding_id("AUD"),
                        domain="finance",
                        anomaly_type="ghost_vendor",
                        severity="critical",
                        rule="GHOST_VENDOR_CHECK",
                        record_id=inv.id,
                        title=f"Invoice {inv.invoice_number} linked to unverified/incomplete vendor {inv.vendor_id}",
                        evidence={
                            "invoice_id": inv.id,
                            "vendor_id": inv.vendor_id,
                            "is_verified": vendor_row.is_verified if vendor_row else False,
                            "tax_id_present": (
                                bool(vendor_row.tax_id.strip()) if vendor_row else False
                            ),
                        },
                        amount_at_risk=_q2(_d(inv.total_amount)),
                        currency=inv.currency,
                        as_of_date=inv.invoice_date,
                        next_step="Freeze disbursement and complete KYC/GSTIN verification.",
                        rule_version=self.rule_version,
                    )
                )
        return findings

    def check_gst_and_tds(self, session: Session, org_id: str = "default") -> list[AuditFinding]:
        findings: list[AuditFinding] = []
        tol = _d(self.rules["gst_tds"]["gst_rate_tolerance"])
        skus = {s.id: s for s in session.query(SKU).filter(SKU.org_id == org_id).all()}
        invoices = session.query(Invoice).filter(Invoice.org_id == org_id).all()

        for inv in invoices:
            if inv.sku_id and inv.sku_id in skus:
                sku = skus[inv.sku_id]
                expected_rate = _d(sku.expected_gst_rate)
                actual_rate = _d(inv.tax_rate)
                if abs(actual_rate - expected_rate) > tol:
                    expected_tax = _q2(_d(inv.subtotal_amount) * expected_rate)
                    actual_tax = _q2(_d(inv.tax_amount))
                    variance = abs(actual_tax - expected_tax)
                    findings.append(
                        AuditFinding(
                            id=make_finding_id("AUD"),
                            domain="finance",
                            anomaly_type="wrong_tax",
                            severity="medium",
                            rule="GST_RATE_VALIDATION",
                            record_id=inv.id,
                            title=f"Invoice {inv.invoice_number} GST rate {actual_rate} differs from SKU {sku.code} expected {expected_rate}",
                            evidence={
                                "invoice_id": inv.id,
                                "sku_code": sku.code,
                                "hsn_code": sku.hsn_code,
                                "expected_rate": str(expected_rate),
                                "actual_rate": str(actual_rate),
                                "tax_variance": str(variance),
                            },
                            amount_at_risk=variance,
                            currency=inv.currency,
                            as_of_date=inv.invoice_date,
                            next_step="Request revised GST tax invoice before claiming ITC.",
                            rule_version=self.rule_version,
                        )
                    )
        return findings

    def check_gl_and_outliers(
        self, session: Session, org_id: str = "default"
    ) -> tuple[list[AuditFinding], dict[str, Any]]:
        findings: list[AuditFinding] = []
        gl_entries = (
            session.query(GeneralLedgerEntry).filter(GeneralLedgerEntry.org_id == org_id).all()
        )
        invoices = session.query(Invoice).filter(Invoice.org_id == org_id).all()

        # 1. Global GL outlier via robust median/MAD + optional IsolationForest
        gl_amounts = [(_d(g.debit_amount) + _d(g.credit_amount)) for g in gl_entries]
        positive_vals = [float(a) for a in gl_amounts if a > Decimal("0")]
        if len(positive_vals) >= 5:
            med = statistics.median(positive_vals)
            abs_devs = [abs(x - med) for x in positive_vals]
            mad = statistics.median(abs_devs) or 1.0
            z_thresh = float(self.rules["outliers"]["gl_robust_z_threshold"])

            iso_flags: set[int] = set()
            try:
                from sklearn.ensemble import IsolationForest  # type: ignore[import-untyped]

                iso = IsolationForest(contamination=0.05, random_state=42)
                preds = iso.fit_predict([[x] for x in positive_vals])
                iso_flags = {idx for idx, p in enumerate(preds) if p == -1}
            except Exception:
                iso_flags = set()

            pos_idx = 0
            for g, amt in zip(gl_entries, gl_amounts):
                if amt <= Decimal("0"):
                    continue
                robust_z = 0.6745 * abs(float(amt) - med) / mad
                is_iso = pos_idx in iso_flags
                pos_idx += 1
                if robust_z >= z_thresh and (is_iso or float(amt) > med * 10):
                    findings.append(
                        AuditFinding(
                            id=make_finding_id("AUD"),
                            domain="finance",
                            anomaly_type="global",
                            severity="critical",
                            rule="GL_GLOBAL_OUTLIER",
                            record_id=g.id,
                            title=f"Global GL outlier on {g.journal_id} ({g.account_code}): {_q2(amt)}",
                            evidence={
                                "gl_id": g.id,
                                "journal_id": g.journal_id,
                                "robust_z": round(robust_z, 2),
                                "median_amount": round(med, 2),
                                "isolation_forest_flag": is_iso,
                            },
                            amount_at_risk=_q2(amt),
                            currency=g.currency,
                            as_of_date=g.posting_date,
                            next_step="Inspect supporting voucher and executive sign-off for outlier GL posting.",
                            rule_version=self.rule_version,
                        )
                    )

        # 2. Weekend / round-amount GL checks
        round_div = _d(self.rules["outliers"]["round_amount_divisor"])
        for g in gl_entries:
            amt = _d(g.debit_amount) + _d(g.credit_amount)
            if g.posting_date.weekday() >= 5 and amt > Decimal("0"):
                findings.append(
                    AuditFinding(
                        id=make_finding_id("AUD"),
                        domain="finance",
                        anomaly_type="weekend_posting",
                        severity="low",
                        rule="GL_WEEKEND_POSTING",
                        record_id=g.id,
                        title=f"Weekend GL posting {g.journal_id} on {g.posting_date.isoformat()}",
                        evidence={"gl_id": g.id, "posting_date": g.posting_date.isoformat()},
                        amount_at_risk=_q2(amt),
                        currency=g.currency,
                        as_of_date=g.posting_date,
                        next_step="Confirm weekend manual journal authorization.",
                        rule_version=self.rule_version,
                    )
                )
            elif amt >= round_div * 10 and (amt % round_div == Decimal("0")):
                findings.append(
                    AuditFinding(
                        id=make_finding_id("AUD"),
                        domain="finance",
                        anomaly_type="round_amount",
                        severity="low",
                        rule="GL_ROUND_AMOUNT",
                        record_id=g.id,
                        title=f"Large round-amount GL posting {g.journal_id}: {_q2(amt)}",
                        evidence={"gl_id": g.id, "amount": str(_q2(amt))},
                        amount_at_risk=_q2(amt),
                        currency=g.currency,
                        as_of_date=g.posting_date,
                        next_step="Verify estimate/accrual support for round-amount entry.",
                        rule_version=self.rule_version,
                    )
                )

        # 3. Local vendor invoice outlier
        min_hist = int(self.rules["outliers"]["min_vendor_history"])
        mult = _d(self.rules["outliers"]["local_vendor_median_multiplier"])
        by_vendor: dict[str, list[Invoice]] = defaultdict(list)
        for inv in invoices:
            by_vendor[inv.vendor_id].append(inv)
        for vendor_id, v_invs in by_vendor.items():
            if len(v_invs) < min_hist:
                continue
            med_val = _d(statistics.median([float(_d(i.total_amount)) for i in v_invs]))
            for inv in v_invs:
                if med_val > Decimal("0") and _d(inv.total_amount) >= med_val * mult:
                    findings.append(
                        AuditFinding(
                            id=make_finding_id("AUD"),
                            domain="finance",
                            anomaly_type="local",
                            severity="high",
                            rule="VENDOR_LOCAL_OUTLIER",
                            record_id=inv.id,
                            title=f"Invoice {inv.invoice_number} ({_q2(_d(inv.total_amount))}) exceeds {mult}x vendor {vendor_id} median ({_q2(med_val)})",
                            evidence={
                                "invoice_id": inv.id,
                                "vendor_id": vendor_id,
                                "vendor_median": str(_q2(med_val)),
                                "invoice_amount": str(_q2(_d(inv.total_amount))),
                            },
                            amount_at_risk=_q2(_d(inv.total_amount)),
                            currency=inv.currency,
                            as_of_date=inv.invoice_date,
                            next_step="Review scope/contract justification for unusual vendor invoice spike.",
                            rule_version=self.rule_version,
                        )
                    )

        # 4. Benford's Law first-digit test across GL + invoices
        digits: list[int] = []
        for val in gl_amounts + [_d(i.total_amount) for i in invoices]:
            d = _first_nonzero_digit(val)
            if d is not None:
                digits.append(d)
        benford_stats: dict[str, Any] = {
            "sample_size": len(digits),
            "chi_square": 0.0,
            "flag": False,
        }
        min_n = int(self.rules["benford"]["min_sample_size"])
        crit = float(self.rules["benford"]["chi_square_critical_0_05_df8"])
        if len(digits) >= min_n:
            n = len(digits)
            chi_sq = 0.0
            observed_dist: dict[int, float] = {}
            for d_digit in range(1, 10):
                obs = digits.count(d_digit)
                exp = BENFORD_EXPECTED[d_digit] * n
                observed_dist[d_digit] = round(obs / n, 4)
                chi_sq += ((obs - exp) ** 2) / exp if exp > 0 else 0.0
            benford_stats = {
                "sample_size": n,
                "chi_square": round(chi_sq, 3),
                "critical_value": crit,
                "observed_distribution": observed_dist,
                "flag": chi_sq > crit,
            }
            if chi_sq > crit:
                findings.append(
                    AuditFinding(
                        id=make_finding_id("AUD"),
                        domain="finance",
                        anomaly_type="benford",
                        severity="medium",
                        rule="BENFORD_FIRST_DIGIT_ANOMALY",
                        record_id="GL_INVOICE_POPULATION",
                        title=f"Benford first-digit chi-square {chi_sq:.2f} exceeds critical {crit}",
                        evidence=benford_stats,
                        amount_at_risk=Decimal("0.00"),
                        next_step="Perform targeted digit-frequency drilldown on manual entries.",
                        rule_version=self.rule_version,
                    )
                )

        return findings, benford_stats

    def check_bank_reconciliation(
        self, session: Session, org_id: str = "default"
    ) -> tuple[list[AuditFinding], dict[str, Any]]:
        findings: list[AuditFinding] = []
        txns = session.query(BankTransaction).filter(BankTransaction.org_id == org_id).all()
        payments = session.query(Payment).filter(Payment.org_id == org_id).all()
        pay_refs = {p.reference_no for p in payments if p.reference_no}

        unmatched: list[BankTransaction] = []
        for t in txns:
            if t.reconciled:
                continue
            if t.reference_no and t.reference_no in pay_refs:
                continue
            matched_amt = any(
                _d(p.amount) == _d(t.amount) and abs((p.payment_date - t.txn_date).days) <= 2
                for p in payments
            )
            if not matched_amt:
                unmatched.append(t)
                findings.append(
                    AuditFinding(
                        id=make_finding_id("AUD"),
                        domain="finance",
                        anomaly_type="bank_unmatched",
                        severity="medium",
                        rule="BANK_REC_UNMATCHED",
                        record_id=t.id,
                        title=f"Unmatched bank transaction {t.id}: {_q2(_d(t.amount))} {t.currency}",
                        evidence={
                            "bank_txn_id": t.id,
                            "reference_no": t.reference_no,
                            "txn_date": t.txn_date.isoformat(),
                            "amount": str(_q2(_d(t.amount))),
                        },
                        amount_at_risk=_q2(_d(t.amount)),
                        currency=t.currency,
                        as_of_date=t.txn_date,
                        next_step="Match bank statement entry to AP payment or record bank fee.",
                        rule_version=self.rule_version,
                    )
                )

        summary = {
            "total_bank_txns": len(txns),
            "unmatched_count": len(unmatched),
            "unmatched_amount": str(_q2(sum((_d(t.amount) for t in unmatched), Decimal("0.00")))),
        }
        return findings, summary

    def compute_ap_aging(
        self, session: Session, org_id: str = "default", as_of: date | None = None
    ) -> dict[str, dict[str, Decimal]]:
        ref_date = as_of or date.today()
        open_invs = (
            session.query(Invoice).filter(Invoice.org_id == org_id, Invoice.status == "open").all()
        )
        aging: dict[str, dict[str, Decimal]] = {}
        for inv in open_invs:
            cur = inv.currency
            if cur not in aging:
                aging[cur] = {
                    "0-30": Decimal("0.00"),
                    "31-60": Decimal("0.00"),
                    "61-90": Decimal("0.00"),
                    "90+": Decimal("0.00"),
                }
            days_past = max(0, (ref_date - inv.due_date).days)
            amt = _q2(_d(inv.total_amount))
            if days_past <= 30:
                aging[cur]["0-30"] += amt
            elif days_past <= 60:
                aging[cur]["31-60"] += amt
            elif days_past <= 90:
                aging[cur]["61-90"] += amt
            else:
                aging[cur]["90+"] += amt
        return aging

    def run_all_audit_checks(
        self, session: Session, org_id: str = "default", as_of: date | None = None
    ) -> AuditReport:
        findings: list[AuditFinding] = []
        findings.extend(self.check_three_way_match(session, org_id=org_id))
        findings.extend(self.check_duplicate_invoices(session, org_id=org_id))
        findings.extend(self.check_split_invoices(session, org_id=org_id))
        findings.extend(self.check_vendor_master(session, org_id=org_id))
        findings.extend(self.check_gst_and_tds(session, org_id=org_id))
        gl_findings, benford_stats = self.check_gl_and_outliers(session, org_id=org_id)
        findings.extend(gl_findings)
        bank_findings, bank_summary = self.check_bank_reconciliation(session, org_id=org_id)
        findings.extend(bank_findings)
        ap_aging = self.compute_ap_aging(session, org_id=org_id, as_of=as_of)

        return AuditReport(
            org_id=org_id,
            rule_version=self.rule_version,
            findings=findings,
            ap_aging=ap_aging,
            benford_stats=benford_stats,
            bank_reconciliation=bank_summary,
        )
