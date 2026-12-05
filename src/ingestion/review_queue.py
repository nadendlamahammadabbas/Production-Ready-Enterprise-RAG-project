"""
Human Review Queue for low-confidence extracted document fields.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import get_settings


@dataclass
class ReviewItem:
    id: str
    doc_id: str
    filename: str
    doc_type: str
    low_confidence_fields: list[str]
    extracted_fields: dict[str, Any]
    min_confidence: float
    status: str = "pending"  # pending | approved | rejected
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


class HumanReviewQueue:
    """Thread-safe JSON-backed queue per namespace for human-in-the-loop extraction review."""

    def __init__(self, namespace: str = "default", base_dir: Path | None = None):
        settings = get_settings()
        root = base_dir or settings.vector_index_dir
        self.path = root / namespace / "review_queue.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._items: list[ReviewItem] = []
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._items = [ReviewItem(**item) for item in raw]

    def _save(self) -> None:
        self.path.write_text(
            json.dumps([asdict(item) for item in self._items], indent=2),
            encoding="utf-8",
        )

    def enqueue(
        self,
        doc_id: str,
        filename: str,
        doc_type: str,
        low_confidence_fields: list[str],
        extracted_fields: dict[str, Any],
        min_confidence: float,
    ) -> ReviewItem:
        item = ReviewItem(
            id=str(uuid.uuid4()),
            doc_id=doc_id,
            filename=filename,
            doc_type=doc_type,
            low_confidence_fields=low_confidence_fields,
            extracted_fields=extracted_fields,
            min_confidence=min_confidence,
        )
        with self._lock:
            self._items.append(item)
            self._save()
        return item

    def list_items(self, status: str | None = None) -> list[ReviewItem]:
        with self._lock:
            if status:
                return [i for i in self._items if i.status == status]
            return list(self._items)

    def resolve(self, item_id: str, status: str) -> ReviewItem | None:
        if status not in ("approved", "rejected"):
            raise ValueError("status must be 'approved' or 'rejected'")
        with self._lock:
            for item in self._items:
                if item.id == item_id:
                    item.status = status
                    self._save()
                    return item
        return None
