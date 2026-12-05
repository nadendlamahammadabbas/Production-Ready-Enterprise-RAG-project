"""
First-class table extraction, structured JSON persistence, and cell/summary chunk generation
(grounded in TAT-QA & FinSage findings: never separate table cells from headers/units).
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.config import get_settings
from src.ingestion.chunker import Chunk
from src.ingestion.document_loader import Document

_PAGE_RE = re.compile(r"^\[Page\s+(\d+)\]$")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_UNIT_RE = re.compile(r"\((INR|USD|EUR|kg|%|units?|days?)\)", re.IGNORECASE)
_SEP_ROW_RE = re.compile(r"^[\|\s:-]+$")


@dataclass
class ExtractedTable:
    table_id: str
    doc_id: str
    filename: str
    caption: str
    headers: list[str]
    units: list[str]
    rows: list[list[str]] = field(default_factory=list)
    page: int | None = None


def extract_tables_from_document(doc: Document) -> list[ExtractedTable]:
    """Extract Markdown pipe tables from a Document, preserving caption, page, headers, and units."""
    lines = doc.content.splitlines()
    tables: list[ExtractedTable] = []
    current_page: int | None = None
    last_caption = doc.metadata.get("filename", "")
    t_idx = 0
    i = 0

    while i < len(lines):
        s = lines[i].strip()
        pm = _PAGE_RE.match(s)
        if pm:
            current_page = int(pm.group(1))
            i += 1
            continue
        hm = _HEADING_RE.match(s)
        if hm:
            last_caption = hm.group(1).strip()
            i += 1
            continue

        if s.startswith("|") and s.endswith("|"):
            block: list[str] = []
            while (
                i < len(lines)
                and lines[i].strip().startswith("|")
                and lines[i].strip().endswith("|")
            ):
                block.append(lines[i].strip())
                i += 1

            parsed_rows: list[list[str]] = []
            for row_str in block:
                if _SEP_ROW_RE.match(row_str):
                    continue
                cells = [c.strip() for c in row_str.strip("|").split("|")]
                parsed_rows.append(cells)

            if len(parsed_rows) >= 2:
                headers = parsed_rows[0]
                units = [(m.group(1) if (m := _UNIT_RE.search(h)) else "") for h in headers]
                tables.append(
                    ExtractedTable(
                        table_id=f"{doc.doc_id}_tbl_{t_idx}",
                        doc_id=doc.doc_id,
                        filename=str(doc.metadata.get("filename", "unknown")),
                        caption=last_caption,
                        headers=headers,
                        units=units,
                        rows=parsed_rows[1:],
                        page=current_page,
                    )
                )
                t_idx += 1
            continue

        if s and not s.startswith("|"):
            last_caption = s[:120]
        i += 1

    return tables


def tables_to_index_chunks(tables: list[ExtractedTable], doc_metadata: dict) -> list[Chunk]:
    """Generate both a table summary chunk AND row-level chunks preserving headers & units."""
    chunks: list[Chunk] = []
    for tbl in tables:
        header_desc = ", ".join(f"{h} ({u})" if u else h for h, u in zip(tbl.headers, tbl.units))
        summary_text = (
            f"Table '{tbl.caption}' from {tbl.filename}"
            + (f" [Page {tbl.page}]" if tbl.page is not None else "")
            + f": Columns [{header_desc}]. Total rows: {len(tbl.rows)}."
        )
        base_meta = {
            **doc_metadata,
            "table_id": tbl.table_id,
            "is_table": True,
            "section": tbl.caption,
        }
        if tbl.page is not None:
            base_meta["page"] = tbl.page

        chunks.append(
            Chunk(
                text=summary_text,
                chunk_id=f"{tbl.table_id}_summary",
                doc_id=tbl.doc_id,
                chunk_index=0,
                metadata={**base_meta, "table_chunk_kind": "summary"},
            )
        )

        for r_idx, row in enumerate(tbl.rows):
            pairs = [
                f"{h}={val}" + (f" {u}" if u else "")
                for h, u, val in zip(tbl.headers, tbl.units, row)
                if val
            ]
            if not pairs:
                continue
            row_text = f"[{tbl.caption} | Row {r_idx + 1}] " + "; ".join(pairs)
            chunks.append(
                Chunk(
                    text=row_text,
                    chunk_id=f"{tbl.table_id}_row_{r_idx}",
                    doc_id=tbl.doc_id,
                    chunk_index=r_idx + 1,
                    metadata={**base_meta, "table_chunk_kind": "row"},
                )
            )
    return chunks


class TableStore:
    """Persists extracted first-class tables as JSON per namespace."""

    def __init__(self, namespace: str = "default", base_dir: Path | None = None):
        settings = get_settings()
        root = base_dir or settings.vector_index_dir
        self.path = root / namespace / "tables.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._tables: dict[str, ExtractedTable] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._tables = {k: ExtractedTable(**v) for k, v in raw.items()}

    def save(self) -> None:
        with self._lock:
            payload = {k: asdict(v) for k, v in self._tables.items()}
            self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def add_tables(self, tables: list[ExtractedTable]) -> None:
        with self._lock:
            for tbl in tables:
                self._tables[tbl.table_id] = tbl

    def delete_by_doc_id(self, doc_id: str) -> int:
        with self._lock:
            to_del = [tid for tid, t in self._tables.items() if t.doc_id == doc_id]
            for tid in to_del:
                self._tables.pop(tid, None)
            return len(to_del)

    def list_tables(self, doc_id: str | None = None) -> list[ExtractedTable]:
        with self._lock:
            vals = list(self._tables.values())
            return [t for t in vals if t.doc_id == doc_id] if doc_id else vals
