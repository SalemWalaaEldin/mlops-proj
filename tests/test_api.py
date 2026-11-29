
"""Tests for the FastAPI application."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api.main import (
    app,
    get_finagent,
    get_vector_store,
)


class FakeAgent:
    """Fake LangGraph agent for API tests."""

    def invoke(self, state):
        return {
            "answer": "Microsoft revenue increased.",
            "intent": "single_document",
            "citations": [
                "MSFT | 2025 | 10-K | Income Statement"
            ],
        }


class BrokenAgent:
    """Agent that simulates an execution failure."""

    def invoke(self, state):
        raise RuntimeError("Simulated agent failure")


@pytest.fixture
def client():
    """Provide a test client with mocked dependencies."""

    app.dependency_overrides[get_finagent] = lambda: FakeAgent()
    app.dependency_overrides[get_vector_store] = lambda: object()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_health_endpoint(client):
    """Health endpoint should return a healthy status."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_query_endpoint_returns_answer(client):
    """Query endpoint should return the agent's answer."""

    response = client.post(
        "/query",
        json={"question": "What was Microsoft's revenue in 2025?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "Microsoft revenue increased."
    assert data["intent"] == "single_document"
    assert len(data["citations"]) == 1


def test_query_rejects_empty_question(client):
    """Query endpoint should reject invalid questions."""

    response = client.post(
        "/query",
        json={"question": ""},
    )

    assert response.status_code == 422


def test_query_handles_agent_failure(client):
    """Query endpoint should handle agent errors."""

    app.dependency_overrides[get_finagent] = lambda: BrokenAgent()

    response = client.post(
        "/query",
        json={"question": "What was Microsoft's revenue?"},
    )

    assert response.status_code == 500


def test_edgar_ingestion_endpoint(client, monkeypatch):
    """Ingestion endpoint should call the SEC pipeline."""

    from src.api import main

    captured = {}

    def fake_ingest_from_edgar(**kwargs):
        captured.update(kwargs)

        return [
            SimpleNamespace(
                ticker="MSFT",
                year=2025,
                document_type="10-K",
                chunk_count=10,
                upserted_count=10,
            )
        ]

    monkeypatch.setattr(
        main,
        "ingest_from_edgar",
        fake_ingest_from_edgar,
    )

    response = client.post(
        "/ingest",
        data={
            "ticker": "MSFT",
            "form_type": "10-K",
            "limit": "3",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert len(response.json()["documents"]) == 1
    assert captured["ticker"] == "MSFT"
    assert captured["form_types"] == ("10-K",)