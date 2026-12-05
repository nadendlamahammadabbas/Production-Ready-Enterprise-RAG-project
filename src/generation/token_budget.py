"""
Token optimization: context budget manager, overlapping-chunk deduplication,
and rolling chat-history summarization.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace

from src.config import get_settings
from src.ingestion.chunker import Chunk


@dataclass
class BudgetStats:
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    chunks_kept: int
    chunks_dropped: int


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


class TokenBudgetManager:
    def __init__(self, max_context_tokens: int | None = None, recent_turns: int | None = None):
        settings = get_settings()
        self.max_context_tokens = (
            max_context_tokens if max_context_tokens is not None else settings.context_token_budget
        )
        self.recent_turns = (
            recent_turns if recent_turns is not None else settings.history_recent_turns
        )

    def pack_context(
        self, ranked_chunks: list[tuple[Chunk, float]], budget: int | None = None
    ) -> tuple[list[tuple[Chunk, float]], BudgetStats]:
        """Deduplicate overlapping chunks and pack within the token budget."""
        limit = budget if budget is not None else self.max_context_tokens
        tokens_before = sum(estimate_tokens(c.text) for c, _ in ranked_chunks)

        deduped: list[tuple[Chunk, float]] = []
        seen_token_sets: list[set[str]] = []

        for chunk, score in ranked_chunks:
            tok_set = set(re.findall(r"[a-z0-9]+", chunk.text.lower()))
            if self._is_near_duplicate(tok_set, seen_token_sets):
                continue
            seen_token_sets.append(tok_set)
            deduped.append((chunk, score))

        selected: list[tuple[Chunk, float]] = []
        used_tokens = 0
        for chunk, score in deduped:
            c_tokens = estimate_tokens(chunk.text)
            if used_tokens + c_tokens <= limit:
                selected.append((chunk, score))
                used_tokens += c_tokens
            else:
                remaining = limit - used_tokens
                if remaining >= 60:
                    compressed = self._compress_preserving_facts(chunk.text, remaining * 4)
                    if compressed:
                        selected.append((replace(chunk, text=compressed), score))
                        used_tokens += estimate_tokens(compressed)
                break

        stats = BudgetStats(
            tokens_before=tokens_before,
            tokens_after=used_tokens,
            tokens_saved=max(0, tokens_before - used_tokens),
            chunks_kept=len(selected),
            chunks_dropped=max(0, len(ranked_chunks) - len(selected)),
        )
        return selected, stats

    def compress_history(
        self, chat_history: list[dict[str, str]] | None
    ) -> tuple[str, list[dict[str, str]]]:
        """
        Keep the most recent `recent_turns` messages verbatim and compress older
        turns into a compact rolling summary.
        """
        if not chat_history:
            return "", []
        if len(chat_history) <= self.recent_turns:
            return "", chat_history

        older = chat_history[: -self.recent_turns]
        recent = chat_history[-self.recent_turns :]
        summary_parts = []
        for turn in older:
            role = turn.get("role", "user")[0].upper()
            snippet = " ".join(turn.get("content", "").split())[:100]
            if snippet:
                summary_parts.append(f"{role}: {snippet}")
        rolling_summary = " | ".join(summary_parts)
        return rolling_summary, recent

    @staticmethod
    def _compress_preserving_facts(text: str, char_cap: int) -> str:
        """
        Trim text to `char_cap` while prioritizing sentences that contain
        numbers, ISO/slash dates, or [Source ...] citations.
        """
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if len(sentences) <= 1:
            return text[:char_cap].rsplit(" ", 1)[0].strip()

        fact_pat = re.compile(r"\d|\[Source\s+\d+|\b\d{4}-\d{2}-\d{2}\b")
        fact_sents = [s for s in sentences if fact_pat.search(s)]
        other_sents = [s for s in sentences if not fact_pat.search(s)]

        kept: list[str] = []
        used = 0
        for sent in fact_sents + other_sents:
            add_len = len(sent) + (1 if kept else 0)
            if used + add_len <= char_cap:
                kept.append(sent)
                used += add_len
        if kept:
            return " ".join(kept)
        return text[:char_cap].rsplit(" ", 1)[0].strip()

    @staticmethod
    def _is_near_duplicate(
        candidate_tokens: set[str], existing_sets: list[set[str]], threshold: float = 0.85
    ) -> bool:
        if not candidate_tokens:
            return False
        for existing in existing_sets:
            if not existing:
                continue
            union = len(candidate_tokens | existing)
            if union > 0 and (len(candidate_tokens & existing) / union) >= threshold:
                return True
        return False
