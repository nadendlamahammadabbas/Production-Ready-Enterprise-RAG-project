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

AnswerIntent = Literal["quick_fact", "explanation", "comparison", "steps", "summary", "table"]
AnswerStyle = Literal["auto", "concise", "detailed", "beginner", "expert"]

_INTENT_RULES: list[tuple[AnswerIntent, re.Pattern[str]]] = [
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


class AdaptiveAnswerPlanner:
    """Detects intent and remembers style preferences per session."""

    def __init__(self, default_style: AnswerStyle = "auto"):
        self.default_style: AnswerStyle = default_style
        self._preferences: dict[str, AnswerStyle] = {}
        self._lock = threading.Lock()

    def set_preference(self, session_id: str, style: AnswerStyle) -> None:
        with self._lock:
            self._preferences[session_id] = style

    def get_preference(self, session_id: str | None) -> AnswerStyle:
        if not session_id:
            return self.default_style
        with self._lock:
            return self._preferences.get(session_id, self.default_style)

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
    ) -> AnswerPlan:
        if requested_style and requested_style != "auto" and session_id:
            self.set_preference(session_id, requested_style)

        style: AnswerStyle = requested_style if requested_style else self.get_preference(session_id)
        intent = self.detect_intent(query)

        parts = [_INTENT_INSTRUCTIONS[intent]]
        style_note = _STYLE_INSTRUCTIONS.get(style, "")
        if style_note:
            parts.append(style_note)

        return AnswerPlan(
            intent=intent,
            style=style,
            instruction=" ".join(parts),
        )
