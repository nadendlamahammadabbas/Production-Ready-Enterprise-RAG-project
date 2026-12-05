"""
Deterministic monetary & quantity primitives (Numbers Rule).

All financial figures MUST use `Decimal` (never float) and carry an ISO-4217
`currency` code and `effective_date`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal


@dataclass(frozen=True)
class Money:
    amount: Decimal
    currency: str = "INR"
    effective_date: date | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.amount, Decimal):
            object.__setattr__(self, "amount", Decimal(str(self.amount)))
        if not self.currency or len(self.currency.strip()) != 3:
            raise ValueError(f"Invalid ISO-4217 currency code: '{self.currency}'")
        object.__setattr__(self, "currency", self.currency.strip().upper())

    def rounded(self, places: str = "0.01") -> Money:
        return Money(
            amount=self.amount.quantize(Decimal(places), rounding=ROUND_HALF_UP),
            currency=self.currency,
            effective_date=self.effective_date,
        )

    def __add__(self, other: Money) -> Money:
        if self.currency != other.currency:
            raise ValueError(f"Currency mismatch: {self.currency} vs {other.currency}")
        return Money(
            amount=self.amount + other.amount,
            currency=self.currency,
            effective_date=self.effective_date or other.effective_date,
        )

    def __sub__(self, other: Money) -> Money:
        if self.currency != other.currency:
            raise ValueError(f"Currency mismatch: {self.currency} vs {other.currency}")
        return Money(
            amount=self.amount - other.amount,
            currency=self.currency,
            effective_date=self.effective_date or other.effective_date,
        )
