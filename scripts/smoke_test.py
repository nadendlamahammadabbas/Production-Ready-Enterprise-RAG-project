"""Smoke test for running Enterprise RAG API (local or Docker Compose)."""

from __future__ import annotations

import os
import sys

import requests


def main() -> int:
    base_url = os.getenv("RAG_BASE_URL", "http://localhost:8000").rstrip("/")
    api_key = os.getenv("API_KEY", "my-test-token-123")
    headers = {"Authorization": f"Bearer {api_key}"}

    r = requests.get(f"{base_url}/health/live", timeout=5)
    r.raise_for_status()
    assert r.json()["status"] == "alive"

    r_ready = requests.get(f"{base_url}/health/ready", timeout=5)
    r_ready.raise_for_status()

    r_who = requests.get(f"{base_url}/iam/whoami", headers=headers, timeout=5)
    r_who.raise_for_status()

    print(f"Smoke test passed against {base_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
