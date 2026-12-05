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

VerificationBadge = Literal["Verified", "Partially verified", "Not enough evidence"]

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

    def verify(self, answer: str, ranked_chunks: list[tuple[Chunk, float]]) -> VerificationResult:
        if not ranked_chunks or any(p in answer.lower() for p in _REFUSAL_PHRASES):
            VERIFICATION_BADGES.labels(badge="Not enough evidence").inc()
            return VerificationResult(
                verified_answer=answer,
                faithfulness_score=0.0 if not ranked_chunks else 1.0,
                badge="Not enough evidence",
            )

        context_text = "\n".join(c.text for c, _ in ranked_chunks)
        context_tokens = self._content_tokens(context_text)
        context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", context_text))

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

        score = len(supported) / len(sentences)

        if score >= 0.8 and not unsupported:
            badge: VerificationBadge = "Verified"
        elif score >= self.min_threshold and supported:
            badge = "Partially verified"
        else:
            badge = "Not enough evidence"

        if self.drop_unsupported and unsupported:
            final_answer = (
                " ".join(supported)
                if supported
                else "Not enough evidence in the provided documents to answer reliably."
            )
        else:
            final_answer = answer

        VERIFICATION_BADGES.labels(badge=badge).inc()
        return VerificationResult(
            verified_answer=final_answer,
            faithfulness_score=round(score, 3),
            badge=badge,
            supported_claims=supported,
            unsupported_claims=unsupported,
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

        # Numbers in a factual claim must be grounded in the context
        claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", claim))
        # Ignore [Source N] citation numbers
        cited_nums = set(re.findall(r"\[Source\s+(\d+)", claim))
        factual_numbers = claim_numbers - cited_nums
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
