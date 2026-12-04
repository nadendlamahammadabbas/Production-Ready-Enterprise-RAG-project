"""
Loads raw source files (PDF, DOCX, TXT, MD, HTML) into a unified
`Document` schema: {content, metadata}. Metadata carries provenance,
which is critical for enterprise RAG (source attribution, access control).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader

from src.monitoring.logger import get_logger
from src.utils.exceptions import DocumentLoadError

logger = get_logger(__name__)


@dataclass
class Document:
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        """Stable content hash — used for dedup and idempotent re-ingestion."""
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()[:16]


class DocumentLoader:
    """Dispatches to the right parser based on file extension."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}

    def load(self, path: str | Path, namespace: str = "default") -> Document:
        path = Path(path)
        if not path.exists():
            raise DocumentLoadError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise DocumentLoadError(
                f"Unsupported file type '{ext}'. Supported: {self.SUPPORTED_EXTENSIONS}"
            )

        try:
            if ext == ".pdf":
                content, extra_meta = self._load_pdf(path)
            elif ext == ".docx":
                content, extra_meta = self._load_docx(path)
            elif ext in (".html", ".htm"):
                content, extra_meta = self._load_html(path)
            else:  # .txt, .md
                content, extra_meta = self._load_text(path)
        except Exception as e:
            logger.error("document_load_failed", path=str(path), error=str(e))
            raise DocumentLoadError(f"Failed to load {path}: {e}") from e

        if not content.strip():
            raise DocumentLoadError(f"Document {path} produced empty content")

        metadata = {
            "source": str(path),
            "filename": path.name,
            "namespace": namespace,
            "file_type": ext.lstrip("."),
            **extra_meta,
        }
        logger.info("document_loaded", filename=path.name, chars=len(content))
        return Document(content=content, metadata=metadata)

    def load_directory(self, dir_path: str | Path, namespace: str = "default") -> list[Document]:
        dir_path = Path(dir_path)
        docs = []
        for file_path in dir_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    docs.append(self.load(file_path, namespace=namespace))
                except DocumentLoadError as e:
                    logger.warning("skipping_unloadable_file", path=str(file_path), error=str(e))
        return docs

    # --- format-specific parsers ---

    @staticmethod
    def _load_pdf(path: Path) -> tuple[str, dict]:
        reader = PdfReader(str(path))
        pages_text = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages_text.append(f"[Page {i + 1}]\n{text}")
        content = "\n\n".join(pages_text)
        meta = {"num_pages": len(reader.pages)}
        return content, meta

    @staticmethod
    def _load_docx(path: Path) -> tuple[str, dict]:
        doc = DocxDocument(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # Tables often carry key structured info in enterprise docs
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip(" |"):
                    paragraphs.append(row_text)
        content = "\n".join(paragraphs)
        return content, {"num_paragraphs": len(doc.paragraphs)}

    @staticmethod
    def _load_html(path: Path) -> tuple[str, dict]:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        title = soup.title.string if soup.title else ""
        content = soup.get_text(separator="\n")
        content = "\n".join(line.strip() for line in content.splitlines() if line.strip())
        return content, {"title": title or ""}

    @staticmethod
    def _load_text(path: Path) -> tuple[str, dict]:
        content = path.read_text(encoding="utf-8", errors="ignore")
        return content, {}
