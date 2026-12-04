"""
Wraps the Anthropic Messages API with production concerns: retries with
exponential backoff on transient failures, timeout handling, and usage
tracking for cost monitoring.
"""

from __future__ import annotations

import time

import anthropic
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import get_settings
from src.generation.base_generator import BaseGenerator
from src.generation.prompt_templates import SYSTEM_PROMPT, build_user_message
from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger
from src.monitoring.metrics import LLM_LATENCY, LLM_TOKENS_USED
from src.utils.exceptions import GenerationError

logger = get_logger(__name__)

_RETRYABLE = (
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.APITimeoutError,
    anthropic.InternalServerError,
)


class ClaudeGenerator(BaseGenerator):
    def __init__(self):
        settings = get_settings()
        if not settings.anthropic_api_key:
            logger.warning("no_anthropic_api_key_set")
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.llm_model
        self.max_tokens = settings.llm_max_tokens
        self.temperature = settings.llm_temperature
        self.max_retries = settings.llm_max_retries

    def generate(self, query: str, ranked_chunks: list[tuple[Chunk, float]]) -> dict:
        """Returns {answer, sources, usage} — sources map back to chunk metadata for citation UI."""
        user_message = build_user_message(query, ranked_chunks)

        @retry(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            retry=retry_if_exception_type(_RETRYABLE),
            reraise=True,
        )
        def _call():
            return self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )

        start = time.perf_counter()
        try:
            response = _call()
        except Exception as e:
            logger.error("llm_generation_failed", error=str(e))
            raise GenerationError(f"LLM generation failed after retries: {e}") from e
        finally:
            LLM_LATENCY.observe(time.perf_counter() - start)

        answer_text = "".join(block.text for block in response.content if block.type == "text")

        LLM_TOKENS_USED.labels(type="input").inc(response.usage.input_tokens)
        LLM_TOKENS_USED.labels(type="output").inc(response.usage.output_tokens)

        sources = [
            {
                "index": i + 1,
                "filename": chunk.metadata.get("filename", "unknown"),
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.chunk_id,
                "relevance_score": score,
                "text_preview": chunk.text[:200],
            }
            for i, (chunk, score) in enumerate(ranked_chunks)
        ]

        return {
            "answer": answer_text,
            "sources": sources,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
        }
