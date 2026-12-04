"""
Tests for IBM IAM, IBM watsonx Orchestrate, IBM Bob, RRF fusion, and API endpoints.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from src.ibm.iam_client import IBMIAMClient, IBMIAMTokenVerifier
from src.ibm.ibm_bob import BobSecurityScanner, IBMBobClient, get_bob_mcp_tools
from src.ibm.watson_orchestrate import (
    WatsonOrchestrateClient,
    build_orchestrate_openapi_spec,
)
from src.ingestion.chunker import Chunk
from src.retrieval.retriever import HybridRetriever
from src.utils.exceptions import AuthError, IBMIntegrationError

# ---------------- IBM IAM ----------------


class TestIBMIAMClient:
    def test_acquires_and_caches_token(self):
        client = IBMIAMClient(api_key="test-ibm-api-key", refresh_buffer_seconds=60)
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "access_token": "iam-token-abc",
            "expires_in": 3600,
            "expiration": time.time() + 3600,
        }
        mock_resp.raise_for_status.return_value = None

        with patch("src.ibm.iam_client.requests.post", return_value=mock_resp) as post_mock:
            t1 = client.get_token()
            t2 = client.get_token()
            assert t1 == "iam-token-abc"
            assert t2 == "iam-token-abc"
            assert post_mock.call_count == 1  # cached

            t3 = client.get_token(force_refresh=True)
            assert t3 == "iam-token-abc"
            assert post_mock.call_count == 2

    def test_missing_api_key_raises(self):
        client = IBMIAMClient(api_key="")
        with pytest.raises(IBMIntegrationError):
            client.get_token()


class TestIBMIAMTokenVerifier:
    @pytest.fixture
    def rsa_keys(self):
        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        public_key = private_key.public_key()
        return private_key, public_key

    def test_verifies_valid_jwt_and_extracts_identity(self, rsa_keys):
        private_key, public_key = rsa_keys
        token = jwt.encode(
            {
                "sub": "IBMid-12345",
                "iam_id": "IBMid-12345",
                "account": {"bss": "acct-999"},
                "scope": "ibm openid rag:read",
                "iss": "https://iam.cloud.ibm.com/identity",
                "exp": int(time.time()) + 600,
            },
            private_key,
            algorithm="RS256",
        )
        fake_jwk_client = MagicMock()
        fake_jwk_client.get_signing_key_from_jwt.return_value = SimpleNamespace(key=public_key)

        verifier = IBMIAMTokenVerifier(
            allowed_accounts=["acct-999"],
            required_scope="rag:read",
            jwk_client=fake_jwk_client,
        )
        identity = verifier.verify_token(token)
        assert identity.subject == "IBMid-12345"
        assert identity.account_id == "acct-999"
        assert identity.auth_type == "ibm_iam"
        assert "rag:read" in identity.scopes

    def test_rejects_unauthorized_account(self, rsa_keys):
        private_key, public_key = rsa_keys
        token = jwt.encode(
            {
                "sub": "IBMid-12345",
                "account": {"bss": "wrong-acct"},
                "iss": "https://iam.cloud.ibm.com/identity",
                "exp": int(time.time()) + 600,
            },
            private_key,
            algorithm="RS256",
        )
        fake_jwk_client = MagicMock()
        fake_jwk_client.get_signing_key_from_jwt.return_value = SimpleNamespace(key=public_key)

        verifier = IBMIAMTokenVerifier(allowed_accounts=["acct-999"], jwk_client=fake_jwk_client)
        with pytest.raises(AuthError):
            verifier.verify_token(token)

    def test_rejects_expired_token(self, rsa_keys):
        private_key, public_key = rsa_keys
        token = jwt.encode(
            {
                "sub": "IBMid-12345",
                "iss": "https://iam.cloud.ibm.com/identity",
                "exp": int(time.time()) - 60,
            },
            private_key,
            algorithm="RS256",
        )
        fake_jwk_client = MagicMock()
        fake_jwk_client.get_signing_key_from_jwt.return_value = SimpleNamespace(key=public_key)

        verifier = IBMIAMTokenVerifier(jwk_client=fake_jwk_client)
        with pytest.raises(AuthError):
            verifier.verify_token(token)


# ---------------- IBM Watson Orchestrate ----------------


class TestWatsonOrchestrate:
    def test_run_agent_with_iam_and_401_retry(self):
        fake_iam = MagicMock(spec=IBMIAMClient)
        fake_iam.is_configured = True
        fake_iam.get_auth_headers.side_effect = [
            {"Authorization": "Bearer expired-token"},
            {"Authorization": "Bearer fresh-token"},
        ]

        resp_401 = MagicMock(status_code=401)
        resp_200 = MagicMock(status_code=200)
        resp_200.json.return_value = {"run_id": "run-123", "status": "completed"}
        resp_200.raise_for_status.return_value = None

        client = WatsonOrchestrateClient(
            base_url="https://api.us-south.watson-orchestrate.cloud.ibm.com/instances/inst1",
            agent_id="agent-001",
            iam_client=fake_iam,
        )

        with patch(
            "src.ibm.watson_orchestrate.requests.post", side_effect=[resp_401, resp_200]
        ) as post_mock:
            res = client.run_agent("Summarize Q3 policy")
            assert res["run_id"] == "run-123"
            assert post_mock.call_count == 2
            assert fake_iam.get_auth_headers.call_args_list[1].kwargs["force_refresh"] is True

    def test_openapi_skill_spec_structure(self):
        spec = build_orchestrate_openapi_spec(
            server_url="https://rag.example.com",
            skill_name="my_rag_skill",
        )
        assert spec["openapi"] == "3.0.3"
        assert spec["x-ibm-skill-name"] == "my_rag_skill"
        assert "/orchestrate/query" in spec["paths"]
        assert "/orchestrate/ingest" in spec["paths"]
        assert "IBM_IAM_OAuth2" in spec["components"]["securitySchemes"]


# ---------------- IBM Bob ----------------


class TestIBMBob:
    def test_security_scanner_redacts_secrets_and_flags_risks(self):
        scanner = BobSecurityScanner()
        sample = (
            "Here is AKIAIOSFODNN7EXAMPLE and api_key='supersecretvalue123' "
            "and DROP TABLE users;"
        )
        res = scanner.scan_and_redact(sample)
        assert res.safe is False
        assert "AKIAIOSFODNN7EXAMPLE" not in res.redacted_text
        assert "[REDACTED_BY_IBM_BOB_GUARDRAIL]" in res.redacted_text
        rules = {f["rule"] for f in res.findings}
        assert "aws_access_key" in rules
        assert "generic_secret_assignment" in rules
        assert "destructive_sql" in rules

    def test_bob_assist_local_rag_modes(self):
        mock_pipeline = MagicMock()
        mock_pipeline.query.return_value = {
            "answer": "Step 1: Migrate module A [Source 1].",
            "sources": [],
            "usage": {"input_tokens": 50, "output_tokens": 20},
        }
        bob = IBMBobClient(base_url="", api_key="")
        res = bob.assist(
            prompt="Plan Java 17 upgrade",
            mode="plan",
            rag_pipeline=mock_pipeline,
            ecosystem="java",
        )
        assert res["mode"] == "plan"
        assert res["backend"] == "local_rag_grounded"
        assert res["security_scan"]["clean"] is True
        called_prompt = mock_pipeline.query.call_args[0][0]
        assert "[IBM Bob Plan Mode]" in called_prompt
        assert "java" in called_prompt

    def test_bob_mcp_tools(self):
        tools = get_bob_mcp_tools()
        names = {t["name"] for t in tools}
        assert "enterprise_rag_ask" in names
        assert "enterprise_rag_plan" in names


# ---------------- Retrieval RRF ----------------


class TestRRFFusion:
    def test_rrf_prioritizes_consensus_chunk(self):
        c1 = Chunk(chunk_id="c1", doc_id="d1", text="alpha", chunk_index=0, metadata={})
        c2 = Chunk(chunk_id="c2", doc_id="d1", text="beta", chunk_index=1, metadata={})
        c3 = Chunk(chunk_id="c3", doc_id="d1", text="gamma", chunk_index=2, metadata={})

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.settings = SimpleNamespace(hybrid_alpha=0.5, rrf_k=60, fusion_method="rrf")

        vec = [(c1, 0.9), (c2, 0.8)]
        bm25 = [(c2, 12.0), (c3, 10.0)]
        fused = retriever._fuse(vec, bm25)
        # c2 appears in both lists, so it must rank #1 under RRF
        assert fused[0][0].chunk_id == "c2"


# ---------------- API Integration ----------------


class TestIBMAPI:
    @pytest.fixture
    def client(self, monkeypatch):
        from src import config

        config.get_settings.cache_clear()
        monkeypatch.setenv("API_KEY", "test-secret-key")
        monkeypatch.setenv("AUTH_MODE", "hybrid")

        # Avoid loading heavy ML models during API routing tests
        fake_pipeline = MagicMock()
        fake_pipeline.query.return_value = {
            "answer": "Grounded answer [Source 1].",
            "sources": [
                {
                    "index": 1,
                    "filename": "policy.txt",
                    "doc_id": "d1",
                    "chunk_id": "c1",
                    "relevance_score": 0.95,
                    "text_preview": "Policy details...",
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "cached": False,
        }
        monkeypatch.setattr("src.api.ibm_router.get_pipeline", lambda ns="default": fake_pipeline)
        monkeypatch.setattr("src.api.main.get_pipeline", lambda ns="default": fake_pipeline)

        from src.api.main import app

        return TestClient(app)

    def test_health_and_openapi_and_mcp(self, client):
        h = client.get("/health")
        assert h.status_code == 200
        assert "X-Request-ID" in h.headers
        body = h.json()
        assert body["ibm_orchestrate_enabled"] is True
        assert body["ibm_bob_enabled"] is True

        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200

        spec = client.get("/orchestrate/skills/openapi.json")
        assert spec.status_code == 200
        assert spec.json()["openapi"] == "3.0.3"

        mcp = client.get("/bob/mcp/tools")
        assert mcp.status_code == 200
        assert len(mcp.json()["tools"]) == 2

    def test_authenticated_endpoints(self, client):
        headers = {"Authorization": "Bearer test-secret-key"}

        who = client.get("/iam/whoami", headers=headers)
        assert who.status_code == 200
        assert who.json()["auth_type"] == "api_key"

        oq = client.post(
            "/orchestrate/query", headers=headers, json={"question": "What is the policy?"}
        )
        assert oq.status_code == 200
        assert "Grounded answer" in oq.json()["answer"]

        bob = client.post(
            "/bob/assist", headers=headers, json={"prompt": "Explain policy", "mode": "ask"}
        )
        assert bob.status_code == 200
        assert bob.json()["mode"] == "ask"
        assert bob.json()["security_scan"]["clean"] is True
