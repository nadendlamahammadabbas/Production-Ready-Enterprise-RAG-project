"""
Loads raw source files (PDF, DOCX, XLSX, CSV, EML, Images, TXT, MD, HTML)
into a unified `Document` schema: {content, metadata}.

Includes:
  - File size & magic-byte validation (prevents DoS & extension spoofing)
  - Scanned-PDF & image-receipt OCR fallback via optional pytesseract
  - Structured table preservation for XLSX, CSV, DOCX, and layout-mode PDF
  - Finance/logistics metadata classification (doc_type, entity, period, version, effective_date)
"""

from __future__ import annotations

import csv
import email
import hashlib
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email import policy as email_policy
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader

from src.config import get_settings
from src.monitoring.logger import get_logger
from src.utils.exceptions import DocumentLoadError

logger = get_logger(__name__)

_DOC_TYPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("invoice", re.compile(r"(?i)\b(tax\s+invoice|invoice\s*(?:no|number|#)|gstin|irn)\b")),
    ("po", re.compile(r"(?i)\b(purchase\s+order|po\s*(?:no|number|#))\b")),
    ("bol", re.compile(r"(?i)\b(bill\s+of\s+lading|b/l\s*no|shipper|consignee|vessel)\b")),
    ("packing_list", re.compile(r"(?i)\b(packing\s+list|gross\s+weight|net\s+weight|cartons)\b")),
    (
        "bank_statement",
        re.compile(r"(?i)\b(bank\s+statement|opening\s+balance|closing\s+balance|ifsc)\b"),
    ),
    ("policy", re.compile(r"(?i)\b(policy|standard|compliance|isa\s+\d+|ind\s+as|incoterms)\b")),
]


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

    SUPPORTED_EXTENSIONS = {
        ".pdf",
        ".docx",
        ".xlsx",
        ".csv",
        ".eml",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".txt",
        ".md",
        ".html",
        ".htm",
    }

    def load(
        self,
        path: str | Path,
        namespace: str = "default",
        extra_metadata: dict[str, Any] | None = None,
    ) -> Document:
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
            elif ext == ".xlsx":
                content, extra_meta = self._load_xlsx(path)
            elif ext == ".csv":
                content, extra_meta = self._load_csv(path)
            elif ext == ".eml":
                content, extra_meta = self._load_eml(path)
            elif ext in (".png", ".jpg", ".jpeg", ".webp"):
                content, extra_meta = self._load_image(path)
            elif ext in (".html", ".htm"):
                content, extra_meta = self._load_html(path)
            else:
                content, extra_meta = self._load_text(path)
        except DocumentLoadError:
            raise
        except Exception as e:
            logger.error("document_load_failed", path=str(path), error=str(e))
            raise DocumentLoadError(f"Failed to load {path}: {e}") from e

        if not content.strip():
            raise DocumentLoadError(f"Document {path} produced empty content")

        doc_type = self._classify_doc_type(content, path.name)
        period_m = re.search(r"\b(20\d{2}[-/](?:0[1-9]|1[0-2])|FY\s*20\d{2}(?:-\d{2})?)\b", content)
        date_m = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", content)

        doc = Document(content=content)
        doc.metadata = {
            "source": str(path),
            "filename": path.name,
            "namespace": namespace,
            "file_type": ext.lstrip("."),
            "doc_type": doc_type,
            "entity": extra_meta.get("entity", ""),
            "period": period_m.group(1) if period_m else "",
            "version": extra_meta.get("version", "1.0"),
            "effective_date": date_m.group(1) if date_m else "",
            "doc_hash": doc.doc_hash,
            "ingested_at": datetime.now(UTC).isoformat(),
            **extra_meta,
            **(extra_metadata or {}),
        }
        logger.info(
            "document_loaded",
            filename=path.name,
            doc_type=doc_type,
            chars=len(content),
            doc_id=doc.doc_id,
        )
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
    def _classify_doc_type(content: str, filename: str) -> str:
        sample = f"{filename}\n{content[:2000]}"
        for doc_type, pattern in _DOC_TYPE_PATTERNS:
            if pattern.search(sample):
                return doc_type
        return "general"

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
        if ext in (".docx", ".xlsx") and not header.startswith(b"PK\x03\x04"):
            raise DocumentLoadError(f"File '{path.name}' failed ZIP/Office magic-byte validation")
        if ext == ".png" and not header.startswith(b"\x89PNG\r\n\x1a\n"):
            raise DocumentLoadError(f"File '{path.name}' failed PNG magic-byte validation")
        if ext in (".jpg", ".jpeg") and not header.startswith(b"\xff\xd8\xff"):
            raise DocumentLoadError(f"File '{path.name}' failed JPEG magic-byte validation")
        if ext == ".webp" and not (header[:4] == b"RIFF" and header[8:12] == b"WEBP"):
            raise DocumentLoadError(f"File '{path.name}' failed WEBP magic-byte validation")
        if ext in (".txt", ".md", ".html", ".htm", ".csv", ".eml") and b"\x00" in header:
            raise DocumentLoadError(f"File '{path.name}' appears to be binary, not text")

    # --- format-specific parsers ---

    @classmethod
    def _load_pdf(cls, path: Path) -> tuple[str, dict[str, Any]]:
        settings = get_settings()
        reader = PdfReader(str(path))
        pages_text: list[str] = []
        ocr_used = False

        for i, page in enumerate(reader.pages):
            try:
                text = (page.extract_text(extraction_mode="layout") or "").strip()
            except TypeError:
                text = (page.extract_text() or "").strip()
            if len(text) < 20 and settings.enable_ocr_fallback:
                ocr_text = cls._ocr_pdf_page(path, page_number=i + 1)
                if ocr_text.strip():
                    text = ocr_text.strip()
                    ocr_used = True
            if text:
                pages_text.append(f"[Page {i + 1}]\n{text}")

        content = "\n\n".join(pages_text)
        return content, {"num_pages": len(reader.pages), "ocr_used": ocr_used}

    @staticmethod
    def _ocr_pdf_page(path: Path, page_number: int) -> str:
        try:
            import pytesseract  # type: ignore[import-untyped]
            from pdf2image import convert_from_path  # type: ignore[import-untyped]

            images = convert_from_path(
                str(path), first_page=page_number, last_page=page_number, dpi=200
            )
            return str(pytesseract.image_to_string(images[0]) or "") if images else ""
        except ImportError:
            logger.debug("ocr_dependencies_not_installed", page=page_number)
            return ""
        except Exception as exc:
            logger.warning("ocr_fallback_failed", path=str(path), page=page_number, error=str(exc))
            return ""

    @classmethod
    def _load_image(cls, path: Path) -> tuple[str, dict[str, Any]]:
        text = cls._ocr_image_file(path)
        if not text.strip():
            raise DocumentLoadError(
                f"Image '{path.name}' produced empty OCR text (ensure Tesseract is installed)"
            )
        return text.strip(), {"ocr_used": True, "num_pages": 1}

    @staticmethod
    def _ocr_image_file(path: Path) -> str:
        try:
            import pytesseract  # type: ignore[import-untyped]
            from PIL import Image

            with Image.open(path) as img:
                return str(pytesseract.image_to_string(img) or "")
        except ImportError:
            logger.debug("image_ocr_dependencies_not_installed")
            return ""
        except Exception as exc:
            logger.warning("image_ocr_failed", path=str(path), error=str(exc))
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
            blocks.append(f"## {text}" if style_name.startswith("Heading") else text)

        for table in doc.tables:
            rows = []
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip(" |"):
                    rows.append(f"| {row_text} |")
            if rows:
                blocks.append("\n".join(rows))

        return "\n\n".join(blocks), {"num_paragraphs": len(doc.paragraphs)}

    @staticmethod
    def _load_xlsx(path: Path) -> tuple[str, dict[str, Any]]:
        import openpyxl

        wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
        sections: list[str] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = []
            for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                cells = [str(c).strip() if c is not None else "" for c in row]
                if not any(cells):
                    continue
                rows.append("| " + " | ".join(cells) + " |")
                if r_idx == 0:
                    rows.append("| " + " | ".join("---" for _ in cells) + " |")
            if rows:
                sections.append(f"## Sheet: {sheet_name}\n" + "\n".join(rows))
        wb.close()
        return "\n\n".join(sections), {"sheet_count": len(wb.sheetnames)}

    @staticmethod
    def _load_csv(path: Path) -> tuple[str, dict[str, Any]]:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        reader = list(csv.reader(raw.splitlines()))
        rows: list[str] = []
        for idx, row in enumerate(reader):
            cells = [c.strip() for c in row]
            if not any(cells):
                continue
            rows.append("| " + " | ".join(cells) + " |")
            if idx == 0:
                rows.append("| " + " | ".join("---" for _ in cells) + " |")
        return "\n".join(rows), {"row_count": max(0, len(reader) - 1)}

    @staticmethod
    def _load_eml(path: Path) -> tuple[str, dict[str, Any]]:
        raw = path.read_bytes()
        msg = email.message_from_bytes(raw, policy=email_policy.default)
        subject = str(msg.get("Subject", "")).strip()
        sender = str(msg.get("From", "")).strip()
        date_hdr = str(msg.get("Date", "")).strip()

        body_parts: list[str] = []
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    payload = part.get_content()
                    if isinstance(payload, str) and payload.strip():
                        body_parts.append(payload.strip())
        else:
            payload = msg.get_content()
            if isinstance(payload, str) and payload.strip():
                body_parts.append(payload.strip())

        header_block = f"Subject: {subject}\nFrom: {sender}\nDate: {date_hdr}".strip()
        content = f"{header_block}\n\n" + "\n\n".join(body_parts)
        return content.strip(), {"subject": subject, "entity": sender}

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
