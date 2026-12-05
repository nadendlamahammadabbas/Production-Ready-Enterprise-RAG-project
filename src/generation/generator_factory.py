"""
Returns the active generator based on settings.llm_provider, with optional
automatic fallback to `settings.llm_fallback_provider` if the primary fails.
"""

from __future__ import annotations

from src.config import get_settings
from src.generation.base_generator import BaseGenerator
from src.ingestion.chunker import Chunk
from src.monitoring.logger import get_logger
from src.utils.exceptions import GenerationError

logger = get_logger(__name__)

LOW_TEMPERATURE_DEFAULT = 0.0
MAX_GROUNDED_TEMPERATURE = 0.2


class FallbackGenerator(BaseGenerator):
    """Wraps a primary and fallback generator, failing over on GenerationError."""

    def __init__(self, primary: BaseGenerator, fallback: BaseGenerator):
        self.primary = primary
        self.fallback = fallback

    def generate(self, query: str, ranked_chunks: list[tuple[Chunk, float]]) -> dict:
        try:
            return self.primary.generate(query, ranked_chunks)
        except GenerationError as exc:
            logger.warning("primary_generator_failed_falling_back", error=str(exc))
            return self.fallback.generate(query, ranked_chunks)


def _build_provider(provider: str) -> BaseGenerator:
    settings = get_settings()
    name = provider.lower().strip()

    if name == "ollama":
        from src.generation.ollama_client import OllamaGenerator

        logger.info("using_generator_backend", provider="ollama", model=settings.ollama_model)
        return OllamaGenerator()

    if name == "anthropic":
        from src.generation.llm_client import ClaudeGenerator

        logger.info("using_generator_backend", provider="anthropic", model=settings.llm_model)
        return ClaudeGenerator()

    if name in {"openai", "gemini"}:
        raise GenerationError(
            f"Provider '{name}' requires external SDK/API key configuration; falling back if configured."
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER '{provider}'. Set it to 'anthropic', 'openai', 'gemini', or 'ollama' in .env"
    )


def get_generator() -> BaseGenerator:
    settings = get_settings()
    primary = _build_provider(settings.llm_provider)
    fallback_name = settings.llm_fallback_provider.strip()
    if fallback_name and fallback_name.lower() != settings.llm_provider.lower():
        fallback = _build_provider(fallback_name)
        return FallbackGenerator(primary=primary, fallback=fallback)
    return primary
