"""Unit tests for deterministic Decimal Money primitive (Numbers Rule)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from src.analytics import Money


class TestMoneyPrimitive:
    def test_decimal_arithmetic_and_rounding(self):
        a = Money(Decimal("100.125"), currency="inr", effective_date=date(2026, 12, 1))
        b = Money(Decimal("49.875"), currency="INR")
        total = (a + b).rounded()
        assert total.amount == Decimal("150.00")
        assert total.currency == "INR"
        assert total.effective_date == date(2026, 12, 1)

        diff = (a - b).rounded()
        assert diff.amount == Decimal("50.25")

    def test_rejects_currency_mismatch_and_invalid_code(self):
        inr = Money(Decimal("10.00"), currency="INR")
        usd = Money(Decimal("10.00"), currency="USD")
        with pytest.raises(ValueError, match="Currency mismatch"):
            _ = inr + usd
        with pytest.raises(ValueError, match="Invalid ISO-4217"):
            Money(Decimal("1.00"), currency="US")
