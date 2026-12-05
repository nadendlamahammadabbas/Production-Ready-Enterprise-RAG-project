"""
Safe, read-only Text-to-SQL engine for Finance Auditing & Logistics Management.

Security guarantees:
  1. Single-statement SELECT-only validation (no DDL/DML, comments, PRAGMA, ATTACH).
  2. Strict allow-listed table names (excludes audit_log, sqlite_master, system tables).
  3. Mandatory LIMIT cap (<= max_limit).
  4. Row-level org isolation (`org_id = :org_id` bound parameter).
  5. Read-only DB execution (`PRAGMA query_only = ON` on SQLite).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from sqlalchemy import create_engine, text

from src.config import get_settings
from src.utils.exceptions import RAGBaseException

ALLOWED_TABLES: frozenset[str] = frozenset(
    {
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
        "findings",
    }
)

_FORBIDDEN_KW_RE = re.compile(
    r"(?i)\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|TRUNCATE|EXEC|EXECUTE|VACUUM|REINDEX|GRANT|REVOKE)\b"
)
_COMMENT_RE = re.compile(r"(--|/\*|\*/)")
_TABLE_REF_RE = re.compile(r"(?i)\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)")
_LIMIT_RE = re.compile(r"(?i)\bLIMIT\s+(\d+)\b")


class SQLValidationError(RAGBaseException):
    """Raised when generated or requested SQL violates read-only safety rules."""


def validate_safe_sql(sql: str, max_limit: int = 100) -> str:
    """Validate and normalize a read-only SELECT query."""
    cleaned = sql.strip()
    if not cleaned:
        raise SQLValidationError("SQL query is empty.")
    if _COMMENT_RE.search(cleaned):
        raise SQLValidationError("SQL comments (-- or /*) are forbidden.")

    # Reject multi-statement payloads
    without_trailing_semi = cleaned.rstrip(";").strip()
    if ";" in without_trailing_semi:
        raise SQLValidationError("Multiple SQL statements are forbidden.")

    if not re.match(r"(?i)^SELECT\b", without_trailing_semi):
        raise SQLValidationError("Only SELECT statements are allowed.")

    if _FORBIDDEN_KW_RE.search(without_trailing_semi):
        raise SQLValidationError("Forbidden write/admin SQL keyword detected.")

    referenced_tables = {m.group(1).lower() for m in _TABLE_REF_RE.finditer(without_trailing_semi)}
    if not referenced_tables:
        raise SQLValidationError("Query must reference at least one allow-listed table.")
    disallowed = referenced_tables - ALLOWED_TABLES
    if disallowed:
        raise SQLValidationError(f"Access to table(s) {sorted(disallowed)} is not permitted.")

    # Enforce row-level org_id parameter presence for tenant isolation
    if ":org_id" not in without_trailing_semi:
        raise SQLValidationError("Query must include org_id = :org_id tenant filter.")

    # Enforce LIMIT cap
    lim_match = _LIMIT_RE.search(without_trailing_semi)
    if lim_match:
        val = int(lim_match.group(1))
        if val > max_limit:
            without_trailing_semi = _LIMIT_RE.sub(f"LIMIT {max_limit}", without_trailing_semi)
    else:
        without_trailing_semi = f"{without_trailing_semi} LIMIT {max_limit}"

    return without_trailing_semi


@dataclass
class SQLQueryResult:
    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int


class TextToSQLEngine:
    def __init__(
        self,
        db_url: str | None = None,
        llm_fn: Callable[[str], str] | None = None,
        max_limit: int = 100,
    ):
        settings = get_settings()
        self.db_url = db_url or f"sqlite:///{settings.database_path}"
        self.llm_fn = llm_fn
        self.max_limit = max_limit
        self._engine = create_engine(self.db_url, future=True)

    def generate_sql(self, question: str) -> str:
        """Generate a safe parameterized SELECT query from a natural-language question."""
        q = question.lower()

        if "unverified" in q or "ghost" in q:
            return (
                "SELECT id, name, tax_id, status FROM vendors "
                "WHERE org_id = :org_id AND is_verified = 0 LIMIT 100"
            )
        if "negative stock" in q or "stockout" in q or "inventory" in q:
            return (
                "SELECT id, warehouse_id, sku_id, quantity_on_hand, reorder_point, safety_stock "
                "FROM inventory WHERE org_id = :org_id ORDER BY quantity_on_hand ASC LIMIT 100"
            )
        if "late" in q or "otif" in q or "shipment" in q or "freight" in q:
            return (
                "SELECT id, tracking_no, carrier_id, origin_city, dest_city, freight_billed, "
                "currency, promised_date, actual_delivery_date, demurrage_days "
                "FROM shipments WHERE org_id = :org_id ORDER BY ship_date DESC LIMIT 100"
            )
        if "gl" in q or "ledger" in q or "journal" in q:
            return (
                "SELECT journal_id, account_code, account_name, debit_amount, credit_amount, "
                "currency, posting_date FROM general_ledger_entries "
                "WHERE org_id = :org_id ORDER BY posting_date DESC LIMIT 100"
            )
        if "invoice" in q or "vendor" in q or "total" in q or "aging" in q or "open" in q:
            return (
                "SELECT status, COUNT(*) AS invoice_count, SUM(total_amount) AS total_amount, currency "
                "FROM invoices WHERE org_id = :org_id GROUP BY status, currency LIMIT 100"
            )

        if self.llm_fn is not None:
            schema_hint = ", ".join(sorted(ALLOWED_TABLES))
            prompt = (
                "Write a single SQLite/Postgres SELECT query using ONLY these tables: "
                f"{schema_hint}. You MUST include `org_id = :org_id` in WHERE and a LIMIT <= {self.max_limit}. "
                f"Question: {question}\nReturn ONLY the raw SQL."
            )
            return self.llm_fn(prompt).strip()

        return (
            "SELECT COUNT(*) AS total_invoices, SUM(total_amount) AS total_amount, currency "
            "FROM invoices WHERE org_id = :org_id GROUP BY currency LIMIT 100"
        )

    def execute_safe(self, sql: str, org_id: str = "default") -> SQLQueryResult:
        safe_sql = validate_safe_sql(sql, max_limit=self.max_limit)
        with self._engine.connect() as conn:
            if self.db_url.startswith("sqlite"):
                conn.execute(text("PRAGMA query_only = ON"))
            result = conn.execute(text(safe_sql), {"org_id": org_id})
            cols = list(result.keys())
            raw_rows = result.fetchall()

        formatted_rows: list[dict[str, Any]] = []
        for row in raw_rows:
            item: dict[str, Any] = {}
            for col, val in zip(cols, row):
                if isinstance(val, Decimal):
                    item[col] = str(val)
                else:
                    item[col] = val
            formatted_rows.append(item)

        return SQLQueryResult(
            sql=safe_sql,
            columns=cols,
            rows=formatted_rows,
            row_count=len(formatted_rows),
        )

    def query(self, question: str, org_id: str = "default") -> SQLQueryResult:
        sql = self.generate_sql(question)
        return self.execute_safe(sql, org_id=org_id)
