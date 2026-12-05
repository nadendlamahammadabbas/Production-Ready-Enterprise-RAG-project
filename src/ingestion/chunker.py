"""
Structure-aware & parent-child chunking.

1. Respects structural boundaries: Markdown headings (# / ## / ###),
   [Page N] markers, fenced code blocks, and pipe tables before falling back
   to paragraph -> sentence -> word -> char splitting.
2. Tracks `section` and `page` metadata on every chunk for accurate citations.
3. Optional parent-child chunking: splits into larger parent blocks
   (`parent_chunk_size`) and smaller child chunks (`chunk_size`), storing
   `parent_id` and `parent_text` in child metadata so retrieval is precise
   while LLM context remains complete.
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

_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_PAGE_RE = re.compile(r"^\[Page\s+(\d+)\]$")


@dataclass
class Chunk:
    text: str
    chunk_id: str
    doc_id: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


class RecursiveChunker:
    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        parent_chunk_size: int | None = None,
        parent_child: bool | None = None,
    ):
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        self.parent_chunk_size = parent_chunk_size or settings.parent_chunk_size
        self.parent_child = (
            parent_child if parent_child is not None else settings.enable_parent_child_chunking
        )
        self.min_chunk_size = settings.min_chunk_size
        if self.chunk_overlap >= self.chunk_size:
            raise ChunkingError("chunk_overlap must be smaller than chunk_size")

    def split_text(self, text: str, max_size: int | None = None) -> list[str]:
        """Structure-aware split followed by single-pass overlap."""
        target = max_size or self.chunk_size
        blocks = self._split_structural_blocks(text)
        base_chunks: list[str] = []
        current = ""

        for block in blocks:
            candidate = f"{current}\n\n{block}" if current else block
            if len(candidate) <= target:
                current = candidate
            else:
                if current:
                    base_chunks.append(current)
                if len(block) > target:
                    base_chunks.extend(self._split(block, _SEPARATORS, target))
                    current = ""
                else:
                    current = block
        if current:
            base_chunks.append(current)

        return self._apply_overlap(base_chunks)

    @staticmethod
    def _split_structural_blocks(text: str) -> list[str]:
        """Group lines into atomic blocks: headings, tables, fenced code, or paragraphs."""
        blocks: list[str] = []
        buf: list[str] = []
        in_code = False

        def flush() -> None:
            if buf:
                joined = "\n".join(buf).strip()
                if joined:
                    blocks.append(joined)
                buf.clear()

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                if in_code:
                    buf.append(line)
                    flush()
                    in_code = False
                else:
                    flush()
                    in_code = True
                    buf.append(line)
                continue

            if in_code:
                buf.append(line)
                continue

            if _HEADING_RE.match(stripped) or _PAGE_RE.match(stripped):
                flush()
                blocks.append(stripped)
                continue

            if not stripped:
                flush()
                continue

            buf.append(line)

        flush()
        return blocks

    def _split(self, text: str, separators: list[str], target: int) -> list[str]:
        if len(text) <= target:
            return [text] if text.strip() else []

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return self._hard_split(text, target)

        parts = text.split(sep)
        chunks: list[str] = []
        current = ""

        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= target:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) > target:
                    chunks.extend(self._split(part, remaining_seps or [""], target))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)

        return chunks

    @staticmethod
    def _hard_split(text: str, target: int) -> list[str]:
        chunks = []
        for i in range(0, len(text), target):
            piece = text[i : i + target]
            if piece.strip():
                chunks.append(piece)
        return chunks

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        if self.chunk_overlap <= 0 or len(chunks) <= 1:
            return chunks
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-self.chunk_overlap :]
            overlapped.append(prev_tail + " " + chunks[i])
        return overlapped

    def chunk_document(self, document: Document) -> list[Chunk]:
        if not document.content.strip():
            return []

        if self.parent_child and self.parent_chunk_size > self.chunk_size:
            return self._chunk_parent_child(document)

        raw_chunks = self.split_text(document.content)
        return self._build_chunks(document, raw_chunks)

    def _chunk_parent_child(self, document: Document) -> list[Chunk]:
        """Build larger parent blocks, then split each into child chunks with parent provenance."""
        parent_texts = self._split_into_parents(document.content)
        all_chunks: list[Chunk] = []
        child_idx = 0
        current_section = document.metadata.get("section", "")
        current_page = document.metadata.get("page")

        for p_idx, parent_text in enumerate(parent_texts):
            parent_id = f"{document.doc_id}_p{p_idx}"
            current_section, current_page = self._extract_markers(
                parent_text, current_section, current_page
            )
            child_texts = self.split_text(parent_text, max_size=self.chunk_size)
            drop_if_small = len(child_texts) > 1 or len(parent_texts) > 1

            for c_text in child_texts:
                cleaned = self._clean_text(c_text)
                if not cleaned:
                    continue
                if drop_if_small and len(cleaned) < self.min_chunk_size:
                    continue
                current_section, current_page = self._extract_markers(
                    cleaned, current_section, current_page
                )
                meta = {
                    **document.metadata,
                    "chunk_index": child_idx,
                    "parent_id": parent_id,
                    "parent_text": self._clean_text(parent_text),
                }
                if current_section:
                    meta["section"] = current_section
                if current_page is not None:
                    meta["page"] = current_page
                all_chunks.append(
                    Chunk(
                        text=cleaned,
                        chunk_id=f"{document.doc_id}_{child_idx}",
                        doc_id=document.doc_id,
                        chunk_index=child_idx,
                        metadata=meta,
                    )
                )
                child_idx += 1

        logger.info(
            "document_chunked_parent_child",
            doc_id=document.doc_id,
            parents=len(parent_texts),
            children=len(all_chunks),
        )
        return all_chunks

    def _split_into_parents(self, text: str) -> list[str]:
        blocks = self._split_structural_blocks(text)
        parents: list[str] = []
        current = ""
        for block in blocks:
            candidate = f"{current}\n\n{block}" if current else block
            if len(candidate) <= self.parent_chunk_size:
                current = candidate
            else:
                if current:
                    parents.append(current)
                if len(block) > self.parent_chunk_size:
                    parents.extend(self._split(block, _SEPARATORS, self.parent_chunk_size))
                    current = ""
                else:
                    current = block
        if current:
            parents.append(current)
        return parents

    def _build_chunks(self, document: Document, raw_chunks: list[str]) -> list[Chunk]:
        drop_if_small = len(raw_chunks) > 1
        chunks: list[Chunk] = []
        current_section = document.metadata.get("section", "")
        current_page = document.metadata.get("page")

        for i, text in enumerate(raw_chunks):
            cleaned = self._clean_text(text)
            if not cleaned:
                continue
            if drop_if_small and len(cleaned) < self.min_chunk_size:
                continue
            current_section, current_page = self._extract_markers(
                cleaned, current_section, current_page
            )
            meta = {**document.metadata, "chunk_index": i}
            if current_section:
                meta["section"] = current_section
            if current_page is not None:
                meta["page"] = current_page
            chunks.append(
                Chunk(
                    text=cleaned,
                    chunk_id=f"{document.doc_id}_{i}",
                    doc_id=document.doc_id,
                    chunk_index=i,
                    metadata=meta,
                )
            )
        logger.info("document_chunked", doc_id=document.doc_id, num_chunks=len(chunks))
        return chunks

    @staticmethod
    def _clean_text(text: str) -> str:
        # Collapse excessive spaces on each line while preserving newlines for tables/code
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
        return "\n".join(line for line in lines if line).strip()

    @staticmethod
    def _extract_markers(
        text: str, current_section: str, current_page: int | None
    ) -> tuple[str, int | None]:
        for line in text.splitlines():
            s = line.strip()
            page_m = _PAGE_RE.match(s)
            if page_m:
                current_page = int(page_m.group(1))
                continue
            head_m = _HEADING_RE.match(s)
            if head_m:
                current_section = head_m.group(2).strip()
        return current_section, current_page

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
