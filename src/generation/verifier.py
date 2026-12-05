"""
Post-generation faithfulness verifier.

Checks each sentence/claim in the generated answer against the retrieved context
chunks, flags or drops unsupported sentences, and assigns a verification badge:
  - "Verified"
  - "Partially verified"
  - "Not enough evidence"
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from src.config import get_settings
from src.ingestion.chunker import Chunk
from src.monitoring.metrics import VERIFICATION_BADGES

VerificationBadge = Literal[
    "Verified",
    "Partially verified",
    "Needs review",
    "Not enough evidence",
]

_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "should",
    "could",
    "may",
    "might",
    "can",
    "to",
    "of",
    "in",
    "for",
    "on",
    "with",
    "at",
    "by",
    "from",
    "as",
    "into",
    "through",
    "during",
    "before",
    "after",
    "and",
    "or",
    "but",
    "if",
    "that",
    "this",
    "these",
    "those",
    "it",
    "its",
    "source",
    "according",
}

_REFUSAL_PHRASES = (
    "couldn't find enough",
    "not enough evidence",
    "does not contain enough information",
    "insufficient context",
    "cannot answer",
)


@dataclass
class VerificationResult:
    verified_answer: str
    faithfulness_score: float
    badge: VerificationBadge
    supported_claims: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)


class FaithfulnessVerifier:
    def __init__(
        self,
        judge_fn: Callable[[str, str], bool] | None = None,
        min_threshold: float | None = None,
        drop_unsupported: bool | None = None,
    ):
        settings = get_settings()
        self.judge_fn = judge_fn
        self.min_threshold = (
            min_threshold if min_threshold is not None else settings.faithfulness_min_threshold
        )
        self.drop_unsupported = (
            drop_unsupported if drop_unsupported is not None else settings.drop_unsupported_claims
        )

    @staticmethod
    def _extract_normalized_numbers(text: str) -> set[str]:
        cleaned = re.sub(r"\[Source\s+\d+[^\]]*\]", "", text)
        raw_nums = re.findall(r"\b\d[\d,]*(?:\.\d+)?%?\b", cleaned)
        out: set[str] = set()
        for raw in raw_nums:
            norm = raw.replace(",", "").rstrip("%")
            out.add(norm)
            if "." in norm:
                out.add(norm.rstrip("0").rstrip(".") or "0")
        return out

    def verify(
        self,
        answer: str,
        ranked_chunks: list[tuple[Chunk, float]],
        tool_numbers: list[str] | set[str] | None = None,
    ) -> VerificationResult:
        if not ranked_chunks or any(p in answer.lower() for p in _REFUSAL_PHRASES):
            VERIFICATION_BADGES.labels(badge="Not enough evidence").inc()
            return VerificationResult(
                verified_answer=answer,
                faithfulness_score=0.0 if not ranked_chunks else 1.0,
                badge="Not enough evidence",
            )

        context_text = "\n".join(c.text for c, _ in ranked_chunks)
        context_tokens = self._content_tokens(context_text)
        context_numbers = self._extract_normalized_numbers(context_text)
        if tool_numbers:
            for tn in tool_numbers:
                context_numbers.update(self._extract_normalized_numbers(str(tn)))

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]
        if not sentences:
            VERIFICATION_BADGES.labels(badge="Not enough evidence").inc()
            return VerificationResult(
                verified_answer=answer,
                faithfulness_score=0.0,
                badge="Not enough evidence",
            )

        supported: list[str] = []
        unsupported: list[str] = []

        for sent in sentences:
            is_supported = self._check_claim(sent, context_text, context_tokens, context_numbers)
            if is_supported:
                supported.append(sent)
            else:
                unsupported.append(sent)

        answer_numbers = self._extract_normalized_numbers(answer)
        unverified_numbers = sorted(n for n in answer_numbers if n not in context_numbers)

        if self.drop_unsupported and unsupported:
            final_answer = (
                " ".join(supported)
                if supported
                else "Not enough evidence in the provided documents to answer reliably."
            )
        else:
            final_answer = answer

        remaining_unverified = sorted(
            n for n in self._extract_normalized_numbers(final_answer) if n not in context_numbers
        )

        score = len(supported) / len(sentences)

        if score >= 0.8 and not unsupported and not unverified_numbers:
            badge: VerificationBadge = "Verified"
        elif remaining_unverified and score >= self.min_threshold:
            badge = "Needs review"
        elif score >= self.min_threshold and supported:
            badge = "Partially verified"
        else:
            badge = "Not enough evidence"

        VERIFICATION_BADGES.labels(badge=badge).inc()
        return VerificationResult(
            verified_answer=final_answer,
            faithfulness_score=round(score, 3),
            badge=badge,
            supported_claims=supported,
            unsupported_claims=unsupported,
            unverified_numbers=unverified_numbers,
        )

    def _check_claim(
        self,
        claim: str,
        context_text: str,
        context_tokens: set[str],
        context_numbers: set[str],
    ) -> bool:
        if self.judge_fn is not None:
            return self.judge_fn(claim, context_text)

        # Numbers in a factual claim must be grounded in the context or tool results
        factual_numbers = self._extract_normalized_numbers(claim)
        if factual_numbers and not factual_numbers.issubset(context_numbers):
            return False

        claim_tokens = self._content_tokens(claim)
        if not claim_tokens:
            return True
        overlap = len(claim_tokens & context_tokens) / len(claim_tokens)
        return overlap >= 0.4

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        cleaned = re.sub(r"\[Source\s+\d+[^\]]*\]", "", text)
        words = re.findall(r"[a-z0-9]+", cleaned.lower())
        return {w for w in words if len(w) > 2 and w not in _STOPWORDS}
