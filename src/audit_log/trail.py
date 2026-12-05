"""
Immutable, append-only SHA-256 hash-chained audit log.

Records every query, SQL execution, document ingestion, guardrail block,
and finding status change with org_id and actor attribution. Any tampering
with historical lines breaks the cryptographic chain detected by
`verify_integrity()`.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditEvent:
    seq: int
    timestamp: str
    org_id: str
    actor: str
    action: str
    resource: str
    outcome: str
    details: dict[str, Any]
    prev_hash: str
    entry_hash: str


def _compute_entry_hash(payload_without_hash: dict[str, Any]) -> str:
    canonical = json.dumps(payload_without_hash, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ImmutableAuditLog:
    """Thread-safe append-only JSONL audit log with SHA-256 hash chaining."""

    def __init__(self, log_path: Path | str | None = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        self._events: list[AuditEvent] = []
        self._lock = threading.Lock()
        if self.log_path and self.log_path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        assert self.log_path is not None
        loaded: list[AuditEvent] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                data = json.loads(raw)
                loaded.append(AuditEvent(**data))
        self._events = loaded

    def record(
        self,
        *,
        org_id: str,
        actor: str,
        action: str,
        resource: str,
        outcome: str = "success",
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        with self._lock:
            seq = len(self._events) + 1
            prev_hash = self._events[-1].entry_hash if self._events else GENESIS_HASH
            ts = datetime.now(UTC).isoformat()
            base_payload: dict[str, Any] = {
                "seq": seq,
                "timestamp": ts,
                "org_id": org_id,
                "actor": actor,
                "action": action,
                "resource": resource,
                "outcome": outcome,
                "details": details or {},
                "prev_hash": prev_hash,
            }
            entry_hash = _compute_entry_hash(base_payload)
            event = AuditEvent(**base_payload, entry_hash=entry_hash)
            self._events.append(event)

            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(event), sort_keys=True) + "\n")
            return event

    def verify_integrity(self) -> tuple[bool, int | None]:
        """Verify the entire hash chain from genesis. Returns (is_valid, failed_seq)."""
        events = self._events
        if self.log_path and self.log_path.exists():
            events = []
            with self.log_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    raw = line.strip()
                    if raw:
                        events.append(AuditEvent(**json.loads(raw)))

        expected_prev = GENESIS_HASH
        for idx, ev in enumerate(events, start=1):
            if ev.seq != idx or ev.prev_hash != expected_prev:
                return False, ev.seq
            base = {
                "seq": ev.seq,
                "timestamp": ev.timestamp,
                "org_id": ev.org_id,
                "actor": ev.actor,
                "action": ev.action,
                "resource": ev.resource,
                "outcome": ev.outcome,
                "details": ev.details,
                "prev_hash": ev.prev_hash,
            }
            if _compute_entry_hash(base) != ev.entry_hash:
                return False, ev.seq
            expected_prev = ev.entry_hash
        return True, None

    def query(
        self,
        *,
        org_id: str | None = None,
        action: str | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        with self._lock:
            out = [
                e
                for e in self._events
                if (org_id is None or e.org_id == org_id) and (action is None or e.action == action)
            ]
            return out[-limit:]
