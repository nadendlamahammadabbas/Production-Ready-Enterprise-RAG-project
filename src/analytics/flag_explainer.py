"""
Bounded-batch LLM flag explainer and prioritizer.

Design grounded in AuditCopilot (arXiv:2512.02726): LLM performance degrades
on large unbatched populations. The deterministic engines detect all anomalies;
this module processes findings in small batches (default <= 5) to summarize
evidence and prioritize human review without performing any arithmetic.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from src.analytics.findings import AuditFinding

SEVERITY_WEIGHT = {"critical": 4, "high": 3, "medium": 2, "low": 1}


class BoundedFlagExplainer:
    """Explains and prioritizes deterministic findings in small batches."""

    def __init__(
        self,
        llm_fn: Callable[[str], str] | None = None,
        batch_size: int = 5,
    ) -> None:
        if batch_size < 1 or batch_size > 10:
            raise ValueError("batch_size must be between 1 and 10 to avoid batch degradation.")
        self.llm_fn = llm_fn
        self.batch_size = batch_size

    def prioritize(self, findings: list[AuditFinding]) -> list[AuditFinding]:
        """Sort deterministically by severity weight, then amount_at_risk descending."""
        ordered = sorted(
            findings,
            key=lambda f: (SEVERITY_WEIGHT.get(f.severity, 0), f.amount_at_risk),
            reverse=True,
        )
        for idx, item in enumerate(ordered, start=1):
            item.priority_rank = idx
        return ordered

    def explain_in_batches(self, findings: list[AuditFinding]) -> list[AuditFinding]:
        """Populate `explanation` on each finding in bounded batches."""
        ordered = self.prioritize(findings)
        for start in range(0, len(ordered), self.batch_size):
            batch = ordered[start : start + self.batch_size]
            if self.llm_fn is None:
                for f in batch:
                    f.explanation = (
                        f"[Deterministic Flag #{f.priority_rank}] Rule {f.rule} triggered on "
                        f"{f.record_id} ({f.severity.upper()}, amount_at_risk={f.amount_at_risk} "
                        f"{f.currency}). Next step: {f.next_step}"
                    )
                continue

            prompt_items = [
                {
                    "id": f.id,
                    "rule": f.rule,
                    "severity": f.severity,
                    "record_id": f.record_id,
                    "title": f.title,
                    "amount_at_risk": str(f.amount_at_risk),
                    "currency": f.currency,
                    "next_step": f.next_step,
                }
                for f in batch
            ]
            prompt = (
                "You are an audit assistant. Explain each deterministic flag below in 1-2 sentences "
                "for human review. Do NOT recalculate numbers; quote only the provided values. "
                "Return JSON mapping finding id -> explanation.\n"
                f"Findings: {json.dumps(prompt_items)}"
            )
            try:
                raw = self.llm_fn(prompt)
                parsed: dict[str, Any] = json.loads(raw)
                for f in batch:
                    f.explanation = str(parsed.get(f.id) or f.title)
            except Exception:
                for f in batch:
                    f.explanation = f"{f.title} (Rule {f.rule}; {f.next_step})"
        return ordered
