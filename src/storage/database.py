"""
Thread-safe SQLite storage for conversations, messages, and user feedback.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import get_settings


class SQLiteStorage:
    def __init__(self, db_path: str | Path | None = None):
        settings = get_settings()
        self.db_path = Path(db_path) if db_path is not None else settings.database_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    comment TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """)

    def create_or_get_conversation(
        self,
        conversation_id: str | None,
        user_id: str,
        namespace: str,
        title: str = "New Chat",
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        cid = conversation_id or str(uuid.uuid4())
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
            if row is not None:
                return dict(row)
            conn.execute(
                "INSERT INTO conversations (id, user_id, namespace, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (cid, user_id, namespace, title[:120], now, now),
            )
            return {
                "id": cid,
                "user_id": user_id,
                "namespace": namespace,
                "title": title[:120],
                "created_at": now,
                "updated_at": now,
            }

    def list_conversations(
        self, user_id: str, search_query: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if search_query:
                like = f"%{search_query.strip()}%"
                rows = conn.execute(
                    "SELECT * FROM conversations WHERE user_id = ? AND title LIKE ? "
                    "ORDER BY updated_at DESC",
                    (user_id, like),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM conversations WHERE user_id = ? ORDER BY updated_at DESC",
                    (user_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_messages(self, conversation_id: str, user_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            conv = conn.execute(
                "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if conv is None:
                return []
            rows = conn.execute(
                "SELECT id, conversation_id, role, content, metadata_json, created_at "
                "FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
                out.append(item)
            return out

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        mid = str(uuid.uuid4())
        meta_json = json.dumps(metadata or {})
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (id, conversation_id, role, content, metadata_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (mid, conversation_id, role, content, meta_json, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return {
            "id": mid,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "metadata": metadata or {},
            "created_at": now,
        }

    def delete_conversation(self, conversation_id: str, user_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            )
            return cur.rowcount > 0

    def add_feedback(
        self,
        conversation_id: str,
        message_id: str,
        user_id: str,
        rating: int,
        comment: str = "",
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        fid = str(uuid.uuid4())
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO feedback (id, conversation_id, message_id, user_id, rating, comment, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (fid, conversation_id, message_id, user_id, rating, comment, now),
            )
        return {
            "id": fid,
            "conversation_id": conversation_id,
            "message_id": message_id,
            "rating": rating,
            "comment": comment,
            "created_at": now,
        }

    def get_feedback_summary(self) -> dict[str, int]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT "
                "COUNT(*) AS total, "
                "COALESCE(SUM(CASE WHEN rating > 0 THEN 1 ELSE 0 END), 0) AS positive, "
                "COALESCE(SUM(CASE WHEN rating < 0 THEN 1 ELSE 0 END), 0) AS negative "
                "FROM feedback"
            ).fetchone()
            return {
                "total": int(row["total"]),
                "positive": int(row["positive"]),
                "negative": int(row["negative"]),
            }
