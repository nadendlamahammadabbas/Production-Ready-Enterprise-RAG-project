"""
Returns the active generator based on settings.llm_provider, so the rest
of the codebase (RAGPipeline, evaluator) doesn't need if/else branches.
"""

from src.config import get_settings
from src.generation.base_generator import BaseGenerator
from src.monitoring.logger import get_logger

logger = get_logger(__name__)


def get_generator() -> BaseGenerator:
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "ollama":
        from src.generation.ollama_client import OllamaGenerator

        logger.info("using_generator_backend", provider="ollama", model=settings.ollama_model)
        return OllamaGenerator()

    if provider == "anthropic":
        from src.generation.llm_client import ClaudeGenerator

        logger.info("using_generator_backend", provider="anthropic", model=settings.llm_model)
        return ClaudeGenerator()

    raise ValueError(
        f"Unknown LLM_PROVIDER '{provider}'. Set it to 'anthropic' or 'ollama' in .env"
    )
