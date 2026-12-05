"""Abstract vector store interface so FAISS / Qdrant / Chroma are swappable."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.ingestion.chunker import Chunk


class BaseVectorStore(ABC):
    @property
    @abstractmethod
    def size(self) -> int: ...

    @abstractmethod
    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def delete_document(self, doc_id: str) -> int: ...

    @abstractmethod
    def has_document(self, doc_id: str) -> bool: ...

    @abstractmethod
    def find_doc_ids_by_filename(self, filename: str) -> list[str]: ...

    @abstractmethod
    def all_chunks(self) -> list[Chunk]: ...

    @abstractmethod
    def save(self) -> None: ...
