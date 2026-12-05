"""
Phase 6 tests: SQLiteStorage, per-user namespace isolation, SSE /chat streaming,
/conversations, /ingest, /documents, and /feedback endpoints.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from src.api.dependencies import resolve_namespace
from src.ibm.iam_client import CallerIdentity
from src.ingestion.chunker import Chunk
from src.storage.database import SQLiteStorage


class TestSQLiteStorage:
    def test_conversations_messages_and_feedback(self, tmp_path):
        db = SQLiteStorage(db_path=tmp_path / "test.db")
        conv = db.create_or_get_conversation(
            None, user_id="user_a", namespace="default", title="Refund policy"
        )
        cid = conv["id"]

        db.add_message(cid, "user", "What is the refund policy?")
        m2 = db.add_message(
            cid, "assistant", "30 days [Source 1].", metadata={"verification_badge": "Verified"}
        )

        # User isolation: user_b cannot see user_a's conversations or messages
        assert db.list_conversations("user_b") == []
        assert db.get_messages(cid, "user_b") == []

        assert len(db.list_conversations("user_a", search_query="Refund")) == 1
        msgs = db.get_messages(cid, "user_a")
        assert len(msgs) == 2
        assert msgs[1]["metadata"]["verification_badge"] == "Verified"

        db.add_feedback(cid, m2["id"], "user_a", rating=1, comment="Accurate")
        summary = db.get_feedback_summary()
        assert summary["total"] == 1
        assert summary["positive"] == 1
        assert summary["negative"] == 0

        assert db.delete_conversation(cid, "user_a") is True
        assert db.delete_conversation(cid, "user_a") is False


class TestUserIsolation:
    def test_resolve_namespace_prefixes_when_enabled(self, monkeypatch):
        from src import config

        config.get_settings.cache_clear()
        monkeypatch.setenv("ENFORCE_USER_ISOLATION", "true")
        ident = CallerIdentity(subject="IBMid-123@org", auth_type="ibm_iam")
        assert resolve_namespace("finance", ident) == "IBMid-123_org__finance"
        config.get_settings.cache_clear()


class TestPhase6Endpoints:
    @pytest.fixture
    def api_client(self, tmp_path, monkeypatch):
        from src import config

        config.get_settings.cache_clear()
        monkeypatch.setenv("API_KEY", "test-secret-key")
        monkeypatch.setenv("AUTH_MODE", "hybrid")
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "api_test.db"))

        fake_storage = SQLiteStorage(db_path=tmp_path / "api_test.db")
        monkeypatch.setattr("src.api.main.get_storage", lambda: fake_storage)

        fake_chunk = Chunk(
            "30 day refund",
            "c1",
            "doc_123",
            0,
            {"filename": "policy.txt", "file_type": "txt", "ingested_at": "2026-12-05T00:00:00Z"},
        )
        fake_pipeline = MagicMock()
        fake_pipeline.vector_store.all_chunks.return_value = [fake_chunk]
        fake_pipeline.vector_store.size = 1
        fake_pipeline.bm25_index.chunks = [fake_chunk]
        fake_pipeline.delete_document.return_value = {"chunks_removed": 1}
        fake_pipeline.ingest_file.return_value = {
            "documents_ingested": 1,
            "chunks_indexed": 1,
            "skipped_duplicates": 0,
        }
        fake_pipeline.query.return_value = {
            "answer": "Customers get a 30-day refund.",
            "sources": [
                {
                    "index": 1,
                    "filename": "policy.txt",
                    "doc_id": "doc_123",
                    "chunk_id": "c1",
                    "relevance_score": 0.95,
                    "text_preview": "30 day refund",
                }
            ],
            "citations": ["policy.txt"],
            "confidence": 0.95,
            "used_chunks": [1],
            "verification_badge": "Verified",
            "faithfulness_score": 1.0,
            "unsupported_claims": [],
            "guardrail_blocked": False,
            "intent": "quick_fact",
            "style": "auto",
            "cache_type": "none",
            "latency_ms": 12.5,
            "token_stats": {"chunks_kept": 1},
            "usage": {"input_tokens": 10, "output_tokens": 6},
            "cached": False,
        }
        monkeypatch.setattr("src.api.main.get_pipeline", lambda ns="default": fake_pipeline)
        monkeypatch.setattr("src.api.ibm_router.get_pipeline", lambda ns="default": fake_pipeline)

        from src.api.main import app

        yield TestClient(app)
        config.get_settings.cache_clear()

    def test_chat_sse_conversations_documents_and_feedback(self, api_client):
        headers = {"Authorization": "Bearer test-secret-key"}

        # 1. SSE /chat stream
        resp = api_client.post(
            "/chat", headers=headers, json={"message": "What is the refund window?"}
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        body = resp.text
        assert "event: metadata" in body
        assert "event: token" in body
        assert "event: done" in body

        done_line = [ln for ln in body.splitlines() if ln.startswith("data: ")][-1]
        done_data = json.loads(done_line.removeprefix("data: "))
        conv_id = done_data["conversation_id"]
        msg_id = done_data["message_id"]
        assert done_data["verification_badge"] == "Verified"

        # 2. Conversations list + get
        convs = api_client.get("/conversations", headers=headers)
        assert convs.status_code == 200
        assert len(convs.json()["conversations"]) == 1

        msgs = api_client.get(f"/conversations/{conv_id}", headers=headers)
        assert msgs.status_code == 200
        assert len(msgs.json()["messages"]) == 2

        # 3. Feedback
        fb = api_client.post(
            "/feedback",
            headers=headers,
            json={
                "conversation_id": conv_id,
                "message_id": msg_id,
                "rating": 1,
                "comment": "Great",
            },
        )
        assert fb.status_code == 200
        fb_sum = api_client.get("/feedback/summary", headers=headers)
        assert fb_sum.json()["positive"] == 1

        # 4. Ingest + Documents list + Delete
        ing = api_client.post(
            "/ingest",
            headers=headers,
            files={"file": ("policy.txt", b"30-day refund policy.", "text/plain")},
            data={"namespace": "default"},
        )
        assert ing.status_code == 200
        assert ing.json()["documents_ingested"] == 1

        docs = api_client.get("/documents", headers=headers)
        assert docs.status_code == 200
        assert docs.json()["documents"][0]["doc_id"] == "doc_123"

        del_doc = api_client.delete("/documents/doc_123", headers=headers)
        assert del_doc.status_code == 200
        assert del_doc.json()["chunks_removed"] == 1

        # 5. Delete conversation
        del_conv = api_client.delete(f"/conversations/{conv_id}", headers=headers)
        assert del_conv.status_code == 200
