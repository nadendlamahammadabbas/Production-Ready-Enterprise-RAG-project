"""
Local LLM generation via Ollama (https://ollama.com). Completely free —
no API key, no per-token cost, no external network call after the model
is pulled once. Trade-off vs. Claude: local open models are noticeably
weaker at instruction-following and staying grounded in context, so this
is best for development/testing, not production-grade accuracy.

Requires Ollama running locally (`ollama serve`, started automatically
by the desktop app) and a model pulled, e.g.:
    ollama pull llama3.1:8b
"""

from __future__ import annotations

import time

import requests

from src.config import get_settings
from src.generation.base_generator import BaseGenerator
from src.generation.prompt_templates import (
    STRUCTURED_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_user_message,
    parse_structured_response,
)
from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger
from src.monitoring.metrics import LLM_LATENCY, LLM_TOKENS_USED
from src.utils.exceptions import GenerationError

logger = get_logger(__name__)


class OllamaGenerator(BaseGenerator):
    def __init__(self):
        settings = get_settings()
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        self.timeout = settings.ollama_timeout_seconds
        self.structured_output = settings.enable_structured_output
        self._check_available()

    def _check_available(self) -> None:
        """Fail fast with a clear message if Ollama isn't running, rather than
        a confusing connection-refused error mid-query."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            if self.model not in models and not any(m.startswith(self.model) for m in models):
                logger.warning(
                    "ollama_model_not_pulled",
                    model=self.model,
                    hint=f"Run: ollama pull {self.model}",
                    available=models,
                )
        except requests.exceptions.RequestException as e:
            logger.warning(
                "ollama_not_reachable",
                base_url=self.base_url,
                error=str(e),
                hint="Install Ollama from https://ollama.com and run 'ollama serve', "
                "or make sure the Ollama desktop app is running.",
            )

    def generate(self, query: str, ranked_chunks: list[tuple[Chunk, float]]) -> dict:
        user_message = build_user_message(query, ranked_chunks)
        sys_prompt = STRUCTURED_SYSTEM_PROMPT if self.structured_output else SYSTEM_PROMPT

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }

        start = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.ConnectionError as e:
            raise GenerationError(
                f"Could not reach Ollama at {self.base_url}. Is Ollama running? "
                f"Install from https://ollama.com, then run 'ollama serve' "
                f"(or start the Ollama desktop app). Original error: {e}"
            ) from e
        except requests.exceptions.Timeout as e:
            raise GenerationError(
                f"Ollama request timed out after {self.timeout}s. Local models can be "
                f"slow on CPU — try a smaller model (e.g. 'ollama pull llama3.2:3b') "
                f"or increase OLLAMA_TIMEOUT_SECONDS."
            ) from e
        except requests.exceptions.RequestException as e:
            raise GenerationError(f"Ollama request failed: {e}") from e
        finally:
            LLM_LATENCY.observe(time.perf_counter() - start)

        answer_text = data.get("message", {}).get("content", "")
        if not answer_text:
            raise GenerationError(f"Ollama returned an empty response: {data}")
        structured = parse_structured_response(answer_text, ranked_chunks)

        # Ollama reports token counts too, when available
        input_tokens = data.get("prompt_eval_count", 0)
        output_tokens = data.get("eval_count", 0)
        LLM_TOKENS_USED.labels(type="input").inc(input_tokens)
        LLM_TOKENS_USED.labels(type="output").inc(output_tokens)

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
            "answer": structured["answer"],
            "citations": structured["citations"],
            "confidence": structured["confidence"],
            "used_chunks": structured["used_chunks"],
            "sources": sources,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }
