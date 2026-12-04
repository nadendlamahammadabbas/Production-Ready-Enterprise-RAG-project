"""
Chunking strategy: recursive splitting that tries to break on natural
boundaries (paragraph > sentence > word > char) before falling back to
a hard character cut. Overlap preserves context across chunk boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.config import get_settings
from src.ingestion.document_loader import Document
from src.monitoring.logger import get_logger
from src.utils.exceptions import ChunkingError

logger = get_logger(__name__)

# Ordered from "most preferred" split point to "least preferred"
_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]


@dataclass
class Chunk:
    text: str
    chunk_id: str
    doc_id: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


class RecursiveChunker:
    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None):
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.min_chunk_size = settings.min_chunk_size
        if self.chunk_overlap >= self.chunk_size:
            raise ChunkingError("chunk_overlap must be smaller than chunk_size")

    def split_text(self, text: str) -> list[str]:
        """Recursively split text using the best available separator, then
        apply overlap exactly once on the resulting flat list of base chunks."""
        base_chunks = self._split(text, _SEPARATORS)
        return self._apply_overlap(base_chunks)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        """Pure recursive splitting — no overlap applied here. Overlap is applied
        exactly once, at the top level in split_text, to avoid compounding across
        recursive calls."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            # Last resort: hard cut, no overlap (overlap applied once at top level)
            return self._hard_split(text)

        parts = text.split(sep) if sep else list(text)
        chunks: list[str] = []
        current = ""

        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) > self.chunk_size:
                    # part itself too big — recurse with a finer separator
                    chunks.extend(self._split(part, remaining_seps or [""]))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)

        return chunks

    def _hard_split(self, text: str) -> list[str]:
        chunks = []
        for i in range(0, len(text), self.chunk_size):
            piece = text[i : i + self.chunk_size]
            if piece.strip():
                chunks.append(piece)
        return chunks

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        """Prepend a tail of the previous chunk to preserve cross-boundary context."""
        if self.chunk_overlap <= 0 or len(chunks) <= 1:
            return chunks
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-self.chunk_overlap :]
            overlapped.append(prev_tail + chunks[i])
        return overlapped

    def chunk_document(self, document: Document) -> list[Chunk]:
        raw_chunks = self.split_text(document.content)
        # Guard: never let the min-chunk-size filter silently drop an entire
        # short document. It should only discard small leftover fragments
        # when there are OTHER, larger chunks alongside them.
        drop_if_small = len(raw_chunks) > 1

        chunks = []
        for i, text in enumerate(raw_chunks):
            cleaned = re.sub(r"\s+", " ", text).strip()
            if not cleaned:
                continue
            if drop_if_small and len(cleaned) < self.min_chunk_size:
                continue
            chunk_id = f"{document.doc_id}_{i}"
            chunks.append(
                Chunk(
                    text=cleaned,
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    chunk_index=i,
                    metadata={**document.metadata, "chunk_index": i},
                )
            )
        logger.info("document_chunked", doc_id=document.doc_id, num_chunks=len(chunks))
        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        all_chunks = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
