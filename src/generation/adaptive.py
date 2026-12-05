"""
Adaptive answer formatting & per-session user style memory.

Detects question intent (`quick_fact`, `explanation`, `comparison`, `steps`,
`summary`, `table`) and combines it with the user's preferred style (`concise`,
`detailed`, `beginner`, `expert`, `auto`) to produce concise formatting
instructions and token-budget hints.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Literal

AnswerIntent = Literal[
    "quick_fact",
    "explanation",
    "comparison",
    "steps",
    "summary",
    "table",
    "workpaper",
    "chart",
]
AnswerStyle = Literal["auto", "concise", "detailed", "beginner", "expert"]
UserRole = Literal["general", "auditor", "finance_manager", "logistics_manager", "executive"]

_INTENT_RULES: list[tuple[AnswerIntent, re.Pattern[str]]] = [
    ("workpaper", re.compile(r"(?i)\b(workpaper|audit\s+trail|evidence\s+log|control\s+test)\b")),
    ("chart", re.compile(r"(?i)\b(chart|plot|graph|trend|visuali[sz]e)\b")),
    ("table", re.compile(r"(?i)\b(table|matrix|tabular|columns?|rows?)\b")),
    (
        "comparison",
        re.compile(r"(?i)\b(compare|comparison|versus|vs\.?|difference between|pros and cons)\b"),
    ),
    (
        "steps",
        re.compile(
            r"(?i)\b(how to|steps|step-by-step|guide|procedure|workflow|install|configure)\b"
        ),
    ),
    (
        "summary",
        re.compile(r"(?i)\b(summarize|summary|tldr|tl;dr|overview|key points|highlights)\b"),
    ),
    ("explanation", re.compile(r"(?i)\b(why|explain|how does|architecture|mechanism)\b")),
]

_INTENT_INSTRUCTIONS: dict[AnswerIntent, str] = {
    "quick_fact": "Give a direct, 1-3 sentence factual answer.",
    "explanation": "Provide a clear, structured explanation with bulleted key mechanisms.",
    "comparison": "Present a side-by-side Markdown comparison table followed by key takeaways.",
    "steps": "Format the response as a numbered step-by-step list.",
    "summary": "Provide a concise bulleted executive summary.",
    "table": "Present the answer primarily as a clean Markdown table.",
    "workpaper": "Format as an audit workpaper: Objective, Evidence/Citations, Exceptions Flagged, and Next Step.",
    "chart": "Provide a structured data table suitable for charting along with key trend takeaways.",
}

_ROLE_RULES: list[tuple[UserRole, re.Pattern[str]]] = [
    (
        "auditor",
        re.compile(
            r"(?i)\b(audit|auditor|workpaper|three[- ]way\s+match|benford|sa\s*240|control|sampling)\b"
        ),
    ),
    (
        "logistics_manager",
        re.compile(
            r"(?i)\b(otif|shipment|carrier|demurrage|warehouse|stockout|reorder|freight|rate\s+card)\b"
        ),
    ),
    (
        "finance_manager",
        re.compile(r"(?i)\b(ap\s+aging|cashflow|gst|tds|ledger|payable|receivable|reconcil)\b"),
    ),
    (
        "executive",
        re.compile(r"(?i)\b(exec|executive|board|cfo|coo|high[- ]level|kpi|risk\s+exposure)\b"),
    ),
]

_ROLE_INSTRUCTIONS: dict[UserRole, str] = {
    "general": "",
    "auditor": "Tailor for an Auditor: highlight rule IDs, control exceptions, and flags for human review.",
    "finance_manager": "Tailor for a Finance Manager: highlight monetary amounts at risk, currency, and tax/GL impact.",
    "logistics_manager": "Tailor for a Logistics Manager: highlight OTIF, carrier SLA, rate-card variance, and stockout risk.",
    "executive": "Tailor for an Executive: lead with bottom-line risk exposure and prioritized decisions.",
}

_STYLE_INSTRUCTIONS: dict[AnswerStyle, str] = {
    "auto": "",
    "concise": "Keep the response ultra-concise and omit background filler.",
    "detailed": "Include thorough technical specifics and edge cases present in the context.",
    "beginner": "Use plain, accessible language and briefly define specialized terms.",
    "expert": "Use precise domain terminology and skip basic introductory explanations.",
}


@dataclass(frozen=True)
class AnswerPlan:
    intent: AnswerIntent
    style: AnswerStyle
    instruction: str
    role: UserRole = "general"


class AdaptiveAnswerPlanner:
    """Detects intent and role, and remembers preferences per session."""

    def __init__(self, default_style: AnswerStyle = "auto", default_role: UserRole = "general"):
        self.default_style: AnswerStyle = default_style
        self.default_role: UserRole = default_role
        self._preferences: dict[str, AnswerStyle] = {}
        self._role_preferences: dict[str, UserRole] = {}
        self._lock = threading.Lock()

    def set_preference(self, session_id: str, style: AnswerStyle) -> None:
        with self._lock:
            self._preferences[session_id] = style

    def get_preference(self, session_id: str | None) -> AnswerStyle:
        if not session_id:
            return self.default_style
        with self._lock:
            return self._preferences.get(session_id, self.default_style)

    def set_role_preference(self, session_id: str, role: UserRole) -> None:
        with self._lock:
            self._role_preferences[session_id] = role

    def get_role_preference(self, session_id: str | None) -> UserRole:
        if not session_id:
            return self.default_role
        with self._lock:
            return self._role_preferences.get(session_id, self.default_role)

    @staticmethod
    def detect_role(query: str) -> UserRole:
        for role, pattern in _ROLE_RULES:
            if pattern.search(query):
                return role
        return "general"

    @staticmethod
    def detect_intent(query: str) -> AnswerIntent:
        for intent, pattern in _INTENT_RULES:
            if pattern.search(query):
                return intent
        return "quick_fact"

    def plan(
        self,
        query: str,
        session_id: str | None = None,
        requested_style: AnswerStyle | None = None,
        requested_role: UserRole | None = None,
    ) -> AnswerPlan:
        if requested_style and requested_style != "auto" and session_id:
            self.set_preference(session_id, requested_style)
        if requested_role and requested_role != "general" and session_id:
            self.set_role_preference(session_id, requested_role)

        style: AnswerStyle = requested_style if requested_style else self.get_preference(session_id)
        detected_role = self.detect_role(query)
        role: UserRole = (
            requested_role
            if requested_role
            else (
                detected_role
                if detected_role != "general"
                else self.get_role_preference(session_id)
            )
        )
        if role != "general" and session_id:
            self.set_role_preference(session_id, role)
        intent = self.detect_intent(query)

        parts = [_INTENT_INSTRUCTIONS[intent]]
        style_note = _STYLE_INSTRUCTIONS.get(style, "")
        if style_note:
            parts.append(style_note)
        role_note = _ROLE_INSTRUCTIONS.get(role, "")
        if role_note:
            parts.append(role_note)

        return AnswerPlan(
            intent=intent,
            style=style,
            instruction=" ".join(parts),
            role=role,
        )
