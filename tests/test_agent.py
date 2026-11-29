
"""Tests for the LangGraph financial analysis agent."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from src.agent.graph import build_agent
from src.agent.prompts import QueryPlan, QueryTarget
from src.config import Settings


class FakePlanner:
    """Mock structured-output planner."""

    def __init__(self, plan: QueryPlan) -> None:
        self.plan = plan

    def invoke(self, messages: list[Any]) -> QueryPlan:
        return self.plan


class FakeAnswerLLM:
    """Mock answer generation LLM."""

    def invoke(self, messages: list[Any]) -> SimpleNamespace:
        return SimpleNamespace(
            content=(
                "Microsoft's revenue increased in the selected period. "
                "[MSFT | 2025 | 10-K | Income Statement]"
            )
        )


class FakeStore:
    """Mock Pinecone vector store."""

    def __init__(self, documents: list[dict[str, Any]]) -> None:
        self.documents = documents
        self.calls: list[dict[str, Any]] = []

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            {
                "query_text": query_text,
                "top_k": top_k,
                "filters": filters,
            }
        )

        return self.documents


def test_agent_plans_and_retrieves_documents() -> None:
    """The graph should plan, retrieve, and generate a grounded answer."""

    plan = QueryPlan(
        intent="single_document",
        targets=[
            QueryTarget(
                ticker="MSFT",
                year=2025,
                document_type="10-K",
            )
        ],
    )

    documents = [
        {
            "id": "doc-1",
            "score": 0.95,
            "text": "Revenue increased during fiscal year 2025.",
            "metadata": {
                "company_ticker": "MSFT",
                "year": 2025,
                "document_type": "10-K",
                "section": "Income Statement",
            },
        }
    ]

    store = FakeStore(documents)

    agent = build_agent(
        settings=Settings(_env_file=None),
        store=store,
        planner=FakePlanner(plan),
        answer_llm=FakeAnswerLLM(),
    )

    result = agent.invoke(
        {"query": "What was Microsoft's revenue in 2025?"}
    )

    assert result["intent"] == "single_document"
    assert len(result["retrieved_docs"]) == 1
    assert "Microsoft's revenue increased" in result["answer"]
    assert "MSFT | 2025 | 10-K | Income Statement" in result["citations"]
    assert store.calls[0]["filters"] == {
        "company_ticker": "MSFT",
        "year": 2025,
        "document_type": "10-K",
    }


def test_agent_comparison_uses_separate_targets() -> None:
    """Comparison targets should result in separate filtered searches."""

    plan = QueryPlan(
        intent="comparison",
        targets=[
            QueryTarget(ticker="AAPL", year=2024),
            QueryTarget(ticker="MSFT", year=2025),
        ],
    )

    store = FakeStore([])

    agent = build_agent(
        settings=Settings(_env_file=None),
        store=store,
        planner=FakePlanner(plan),
        answer_llm=FakeAnswerLLM(),
    )

    result = agent.invoke(
        {"query": "Compare Apple 2024 and Microsoft 2025."}
    )

    assert result["intent"] == "comparison"
    assert len(store.calls) == 2

    assert store.calls[0]["filters"] == {
        "company_ticker": "AAPL",
        "year": 2024,
    }

    assert store.calls[1]["filters"] == {
        "company_ticker": "MSFT",
        "year": 2025,
    }

    assert result["citations"] == []


def test_agent_handles_empty_retrieval() -> None:
    """The agent should not invent answers when no documents are found."""

    plan = QueryPlan(intent="single_document", targets=[])

    agent = build_agent(
        settings=Settings(_env_file=None),
        store=FakeStore([]),
        planner=FakePlanner(plan),
        answer_llm=FakeAnswerLLM(),
    )

    result = agent.invoke(
        {"query": "What is the revenue of an unknown company?"}
    )

    assert result["answer"]
    assert result["citations"] == []
    assert "could not find relevant" in result["answer"].lower()