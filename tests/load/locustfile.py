"""Locust load test for Enterprise RAG API (/health, /query, /chat)."""

from locust import HttpUser, between, task


class RAGApiUser(HttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self):
        self.headers = {"Authorization": "Bearer my-test-token-123"}

    @task(2)
    def health(self):
        self.client.get("/health")

    @task(3)
    def query(self):
        self.client.post(
            "/query",
            headers=self.headers,
            json={"question": "What is the refund policy?", "namespace": "default"},
        )
