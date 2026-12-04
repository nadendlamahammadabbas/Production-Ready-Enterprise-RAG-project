"""Custom exceptions so callers (API layer) can map failures to correct HTTP codes."""


class RAGBaseException(Exception):
    """Base class for all RAG system errors."""


class DocumentLoadError(RAGBaseException):
    """Raised when a source document cannot be parsed."""


class ChunkingError(RAGBaseException):
    """Raised when chunking produces invalid output."""


class EmbeddingError(RAGBaseException):
    """Raised when the embedding model fails."""


class VectorStoreError(RAGBaseException):
    """Raised on FAISS index read/write/search failures."""


class RetrievalError(RAGBaseException):
    """Raised when the retrieval pipeline fails."""


class GenerationError(RAGBaseException):
    """Raised when the LLM call fails after retries."""


class CacheError(RAGBaseException):
    """Raised on cache backend failures (non-fatal — should degrade gracefully)."""


class AuthError(RAGBaseException):
    """Raised on invalid/missing API credentials."""


class IBMIntegrationError(RAGBaseException):
    """Raised when an IBM Cloud / IAM / Orchestrate / Bob integration fails."""
