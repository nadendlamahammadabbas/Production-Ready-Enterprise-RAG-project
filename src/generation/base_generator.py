"""
Common interface for LLM generation backends. Both the Claude API client
and the local Ollama client implement this so the rest of the pipeline
(RAGPipeline, evaluator, API layer) never needs to know which one is active.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.ingestion.chunker import Chunk


class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, query: str, ranked_chunks: list[tuple[Chunk, float]]) -> dict:
        """Returns {answer: str, sources: list[dict], usage: dict}."""
        ...
