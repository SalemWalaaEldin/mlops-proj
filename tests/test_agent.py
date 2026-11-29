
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


def test_agent_auto_ingests_missing_ticker_and_caches_attempt() -> None:
    """Empty retrieval for a ticker should trigger one auto-ingest and re-query."""
    plan = QueryPlan(
        intent="single_document",
        targets=[QueryTarget(ticker="AAPL", year=2025, document_type="10-K")],
    )

    class AutoIngestStore(FakeStore):
        def __init__(self) -> None:
            super().__init__([])

    store = AutoIngestStore()
    ingest_calls: list[dict[str, Any]] = []

    def fake_ingest(**kwargs: Any) -> list[dict[str, Any]]:
        ingest_calls.append(kwargs)
        store.documents = [
            {
                "id": "aapl-1",
                "score": 0.92,
                "text": "Apple Services revenue grew 14% in 2025.",
                "metadata": {
                    "company_ticker": "AAPL",
                    "year": 2025,
                    "document_type": "10-K",
                    "section": "MD&A",
                },
            }
        ]
        return [{"ticker": "AAPL", "upserted_count": 1}]

    agent = build_agent(
        settings=Settings(_env_file=None),
        store=store,
        planner=FakePlanner(plan),
        answer_llm=FakeAnswerLLM(),
        ingest_fn=fake_ingest,
    )

    result = agent.invoke({"query": "What was Apple's Services revenue in 2025?"})
    assert len(ingest_calls) == 1
    assert ingest_calls[0]["ticker"] == "AAPL"
    assert ingest_calls[0]["form_types"] == ("10-K",)
    assert len(store.calls) == 2
    assert "AAPL | 2025 | 10-K | MD&A" in result["citations"]


def test_agent_auto_ingest_failure_falls_back_gracefully() -> None:
    """If auto-ingestion raises, the agent should still return a clean fallback."""
    plan = QueryPlan(
        intent="single_document",
        targets=[QueryTarget(ticker="NVDA", year=2025)],
    )

    def failing_ingest(**kwargs: Any) -> list[Any]:
        raise RuntimeError("SEC EDGAR unavailable")

    agent = build_agent(
        settings=Settings(_env_file=None),
        store=FakeStore([]),
        planner=FakePlanner(plan),
        answer_llm=FakeAnswerLLM(),
        ingest_fn=failing_ingest,
    )

    result = agent.invoke({"query": "What was NVIDIA's revenue in 2025?"})
    assert result["citations"] == []
    assert "could not find relevant" in result["answer"].lower()


def test_agent_uses_xbrl_fast_path_for_numeric_queries() -> None:
    """Numeric queries on missing tickers should return XBRL facts without blocking."""
    plan = QueryPlan(
        intent="single_document",
        targets=[QueryTarget(ticker="NVDA", year=2025, document_type="10-K")],
    )
    xbrl_calls: list[str] = []
    bg_calls: list[str] = []

    def fake_xbrl(
        ticker: str,
        year: int | None,
        document_type: str,
        settings: Settings,
    ) -> list[dict[str, Any]]:
        xbrl_calls.append(ticker)
        return [
            {
                "id": "xbrl_NVDA_2025_10-K",
                "score": 1.0,
                "text": "| Total Revenue | $130.50B |",
                "metadata": {
                    "company_ticker": "NVDA",
                    "year": 2025,
                    "document_type": "10-K",
                    "section": "SEC XBRL Financial Facts",
                },
            }
        ]

    def fake_ingest(**kwargs: Any) -> list[Any]:
        bg_calls.append(kwargs["ticker"])
        return []

    agent = build_agent(
        settings=Settings(_env_file=None),
        store=FakeStore([]),
        planner=FakePlanner(plan),
        answer_llm=FakeAnswerLLM(),
        xbrl_fn=fake_xbrl,
        ingest_fn=fake_ingest,
        background_ingest=False,
    )

    result = agent.invoke({"query": "What was NVIDIA's total revenue in 2025?"})
    assert xbrl_calls == ["NVDA"]
    assert bg_calls == []
    assert "NVDA | 2025 | 10-K | SEC XBRL Financial Facts" in result["citations"]


def test_agent_runs_full_ingest_for_narrative_queries_even_with_xbrl() -> None:
    """Qualitative queries (e.g. risk factors) should still run full EDGAR ingestion."""
    plan = QueryPlan(
        intent="single_document",
        targets=[QueryTarget(ticker="NVDA", year=2025, document_type="10-K")],
    )
    ingest_calls: list[str] = []

    def fake_xbrl(**kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "id": "xbrl_NVDA_2025_10-K",
                "score": 1.0,
                "text": "| Total Revenue | $130.50B |",
                "metadata": {
                    "company_ticker": "NVDA",
                    "year": 2025,
                    "document_type": "10-K",
                    "section": "SEC XBRL Financial Facts",
                },
            }
        ]

    def fake_ingest(**kwargs: Any) -> list[dict[str, Any]]:
        ingest_calls.append(kwargs["ticker"])
        return [{"ticker": "NVDA", "upserted_count": 1}]

    agent = build_agent(
        settings=Settings(_env_file=None),
        store=FakeStore([]),
        planner=FakePlanner(plan),
        answer_llm=FakeAnswerLLM(),
        xbrl_fn=fake_xbrl,
        ingest_fn=fake_ingest,
    )

    result = agent.invoke({"query": "What were NVIDIA's key risk factors in 2025?"})
    assert ingest_calls == ["NVDA"]
    assert "NVDA | 2025 | 10-K | SEC XBRL Financial Facts" in result["citations"]