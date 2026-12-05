"""
Loads raw source files (PDF, DOCX, TXT, MD, HTML) into a unified
`Document` schema: {content, metadata}.

Includes:
  - File size & magic-byte validation (prevents DoS & extension spoofing)
  - Scanned-PDF OCR fallback via optional pytesseract + pdf2image
  - Rich provenance metadata (source, page markers, section, doc_hash, timestamp)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader

from src.config import get_settings
from src.monitoring.logger import get_logger
from src.utils.exceptions import DocumentLoadError

logger = get_logger(__name__)


@dataclass
class Document:
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def doc_hash(self) -> str:
        """Full SHA-256 content hash."""
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()

    @property
    def doc_id(self) -> str:
        """Stable 16-char content hash prefix — used for dedup and idempotent re-ingestion."""
        return self.doc_hash[:16]


class DocumentLoader:
    """Dispatches to the right parser based on file extension after validation."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}

    def load(self, path: str | Path, namespace: str = "default") -> Document:
        path = Path(path)
        if not path.exists() or not path.is_file():
            raise DocumentLoadError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise DocumentLoadError(
                f"Unsupported file type '{ext}'. Supported: {self.SUPPORTED_EXTENSIONS}"
            )

        self._validate_file_size_and_signature(path, ext)

        try:
            if ext == ".pdf":
                content, extra_meta = self._load_pdf(path)
            elif ext == ".docx":
                content, extra_meta = self._load_docx(path)
            elif ext in (".html", ".htm"):
                content, extra_meta = self._load_html(path)
            else:  # .txt, .md
                content, extra_meta = self._load_text(path)
        except DocumentLoadError:
            raise
        except Exception as e:
            logger.error("document_load_failed", path=str(path), error=str(e))
            raise DocumentLoadError(f"Failed to load {path}: {e}") from e

        if not content.strip():
            raise DocumentLoadError(f"Document {path} produced empty content")

        doc = Document(content=content)
        doc.metadata = {
            "source": str(path),
            "filename": path.name,
            "namespace": namespace,
            "file_type": ext.lstrip("."),
            "doc_hash": doc.doc_hash,
            "ingested_at": datetime.now(UTC).isoformat(),
            **extra_meta,
        }
        logger.info("document_loaded", filename=path.name, chars=len(content), doc_id=doc.doc_id)
        return doc

    def load_directory(self, dir_path: str | Path, namespace: str = "default") -> list[Document]:
        dir_path = Path(dir_path)
        docs = []
        for file_path in sorted(dir_path.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    docs.append(self.load(file_path, namespace=namespace))
                except DocumentLoadError as e:
                    logger.warning("skipping_unloadable_file", path=str(file_path), error=str(e))
        return docs

    @staticmethod
    def _validate_file_size_and_signature(path: Path, ext: str) -> None:
        settings = get_settings()
        max_bytes = settings.max_file_size_mb * 1024 * 1024
        size = path.stat().st_size
        if size == 0:
            raise DocumentLoadError(f"File '{path.name}' is empty (0 bytes)")
        if size > max_bytes:
            raise DocumentLoadError(
                f"File '{path.name}' ({size} bytes) exceeds limit of {settings.max_file_size_mb} MB"
            )

        with open(path, "rb") as f:
            header = f.read(16)

        if ext == ".pdf" and not header.startswith(b"%PDF-"):
            raise DocumentLoadError(f"File '{path.name}' failed PDF magic-byte validation")
        if ext == ".docx" and not header.startswith(b"PK\x03\x04"):
            raise DocumentLoadError(f"File '{path.name}' failed DOCX/ZIP magic-byte validation")
        if ext in (".txt", ".md", ".html", ".htm") and b"\x00" in header:
            raise DocumentLoadError(f"File '{path.name}' appears to be binary, not text")

    # --- format-specific parsers ---

    @classmethod
    def _load_pdf(cls, path: Path) -> tuple[str, dict[str, Any]]:
        settings = get_settings()
        reader = PdfReader(str(path))
        pages_text: list[str] = []
        ocr_used = False

        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if len(text) < 20 and settings.enable_ocr_fallback:
                ocr_text = cls._ocr_pdf_page(path, page_number=i + 1)
                if ocr_text.strip():
                    text = ocr_text.strip()
                    ocr_used = True
            if text:
                pages_text.append(f"[Page {i + 1}]\n{text}")

        content = "\n\n".join(pages_text)
        meta: dict[str, Any] = {
            "num_pages": len(reader.pages),
            "ocr_used": ocr_used,
        }
        return content, meta

    @staticmethod
    def _ocr_pdf_page(path: Path, page_number: int) -> str:
        """
        Optional OCR fallback for scanned PDFs using pdf2image + pytesseract.
        Fails gracefully if OCR binaries/packages are unavailable.
        """
        try:
            import pytesseract  # type: ignore[import-untyped]
            from pdf2image import convert_from_path  # type: ignore[import-untyped]

            images = convert_from_path(
                str(path),
                first_page=page_number,
                last_page=page_number,
                dpi=200,
            )
            if not images:
                return ""
            return str(pytesseract.image_to_string(images[0]) or "")
        except ImportError:
            logger.debug("ocr_dependencies_not_installed", page=page_number)
            return ""
        except Exception as exc:
            logger.warning("ocr_fallback_failed", path=str(path), page=page_number, error=str(exc))
            return ""

    @staticmethod
    def _load_docx(path: Path) -> tuple[str, dict[str, Any]]:
        doc = DocxDocument(str(path))
        blocks: list[str] = []
        for p in doc.paragraphs:
            text = p.text.strip()
            if not text:
                continue
            style_name = (p.style.name if p.style else "") or ""
            if style_name.startswith("Heading"):
                blocks.append(f"## {text}")
            else:
                blocks.append(text)

        # Preserve tables as Markdown pipe tables so structure-aware chunker keeps rows intact
        for table in doc.tables:
            rows = []
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip(" |"):
                    rows.append(f"| {row_text} |")
            if rows:
                blocks.append("\n".join(rows))

        content = "\n\n".join(blocks)
        return content, {"num_paragraphs": len(doc.paragraphs)}

    @staticmethod
    def _load_html(path: Path) -> tuple[str, dict[str, Any]]:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        content = soup.get_text(separator="\n")
        content = "\n".join(line.strip() for line in content.splitlines() if line.strip())
        return content, {"title": title}

    @staticmethod
    def _load_text(path: Path) -> tuple[str, dict[str, Any]]:
        content = path.read_text(encoding="utf-8", errors="ignore")
        return content, {}
