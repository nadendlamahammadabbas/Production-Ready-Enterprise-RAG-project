"""
Query understanding & expansion for high-accuracy retrieval.

Supports toggleable techniques:
  1. Follow-up query rewriting using chat history (LLM-backed or zero-cost heuristic)
  2. Multi-query expansion (paraphrase/keyword variants fused via RRF)
  3. HyDE (Hypothetical Document Embeddings) for dense semantic search
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from src.config import get_settings
from src.monitoring.logger import get_logger

logger = get_logger(__name__)

_FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|above|previous)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "what",
    "is",
    "the",
    "a",
    "an",
    "of",
    "for",
    "to",
    "in",
    "on",
    "with",
    "how",
    "does",
    "do",
    "are",
    "was",
    "were",
    "can",
    "you",
    "tell",
    "me",
    "about",
    "explain",
    "describe",
    "please",
    "and",
    "or",
}


@dataclass
class ProcessedQuery:
    original_query: str
    standalone_query: str
    search_queries: list[str] = field(default_factory=list)
    hyde_document: str | None = None


class QueryProcessor:
    def __init__(self, llm_fn: Callable[[str], str] | None = None):
        self.settings = get_settings()
        self.llm_fn = llm_fn

    def process(
        self,
        query: str,
        chat_history: list[dict[str, str]] | None = None,
        enable_rewrite: bool | None = None,
        enable_multi_query: bool | None = None,
        enable_hyde: bool | None = None,
    ) -> ProcessedQuery:
        clean = " ".join(query.split())
        if not clean:
            return ProcessedQuery(original_query=query, standalone_query="", search_queries=[])

        use_rewrite = (
            self.settings.enable_query_rewrite if enable_rewrite is None else enable_rewrite
        )
        use_multi = (
            self.settings.enable_multi_query if enable_multi_query is None else enable_multi_query
        )
        use_hyde = self.settings.enable_hyde if enable_hyde is None else enable_hyde

        standalone = (
            self.rewrite_with_history(clean, chat_history)
            if use_rewrite and chat_history
            else clean
        )

        queries = [standalone]
        if use_multi:
            queries = self.expand_multi_query(standalone, count=self.settings.multi_query_count)

        hyde_doc = self.generate_hyde(standalone) if use_hyde else None

        return ProcessedQuery(
            original_query=query,
            standalone_query=standalone,
            search_queries=queries,
            hyde_document=hyde_doc,
        )

    def rewrite_with_history(self, query: str, chat_history: list[dict[str, str]] | None) -> str:
        if not chat_history:
            return query

        if self.llm_fn is not None:
            recent = chat_history[-4:]
            history_str = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')[:300]}" for m in recent
            )
            prompt = (
                "Rewrite the follow-up question into a self-contained search query using the "
                "chat history. Return ONLY the rewritten query.\n\n"
                f"History:\n{history_str}\n\nFollow-up: {query}"
            )
            try:
                rewritten = " ".join(self.llm_fn(prompt).split())
                if rewritten:
                    return rewritten
            except Exception as exc:
                logger.warning("llm_query_rewrite_failed", error=str(exc))

        # Deterministic fallback: if follow-up contains pronouns, attach prior user topic
        if _FOLLOWUP_PRONOUN_RE.search(query):
            prior_users = [
                m.get("content", "")
                for m in reversed(chat_history)
                if m.get("role") == "user" and m.get("content")
            ]
            if prior_users:
                topic_terms = [
                    w
                    for w in re.findall(r"[A-Za-z0-9_-]+", prior_users[0])
                    if w.lower() not in _STOPWORDS
                ][:6]
                if topic_terms:
                    return f"{query} (context: {' '.join(topic_terms)})"
        return query

    def expand_multi_query(self, query: str, count: int = 3) -> list[str]:
        variants = [query]
        if self.llm_fn is not None:
            prompt = (
                f"Generate {max(count - 1, 1)} diverse search query paraphrases for:\n"
                f"{query}\nReturn one per line, no numbering."
            )
            try:
                raw = self.llm_fn(prompt)
                for line in raw.splitlines():
                    cleaned = " ".join(line.split())
                    if cleaned and cleaned not in variants:
                        variants.append(cleaned)
                return variants[:count]
            except Exception as exc:
                logger.warning("llm_multi_query_failed", error=str(exc))

        # Deterministic keyword-focused fallback variant
        keywords = [w for w in re.findall(r"[A-Za-z0-9_-]+", query) if w.lower() not in _STOPWORDS]
        if keywords:
            kw_query = " ".join(keywords)
            if kw_query.lower() != query.lower():
                variants.append(kw_query)
        return variants[:count]

    def generate_hyde(self, query: str) -> str | None:
        if self.llm_fn is None:
            return None
        prompt = (
            "Write a concise 2-sentence factual passage that would directly answer "
            f"the following question:\n{query}"
        )
        try:
            doc = " ".join(self.llm_fn(prompt).split())
            return doc or None
        except Exception as exc:
            logger.warning("hyde_generation_failed", error=str(exc))
            return None
