
"""LangGraph workflow for grounded financial document analysis."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from src.agent.prompts import (
    ANSWER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    QueryPlan,
)
from src.agent.state import AgentState
from src.config import (
    Settings,
    configure_langsmith,
    get_settings,
)
from src.indexing.pinecone_store import PineconeVectorStore
from src.ingestion.edgar_client import EdgarClient, extract_xbrl_documents
from src.ingestion.pipeline import ingest_from_edgar

logger = logging.getLogger(__name__)

_NARRATIVE_KEYWORDS = (
    "risk",
    "md&a",
    "management",
    "discussion",
    "strategy",
    "outlook",
    "lawsuit",
    "litigation",
    "competit",
    "segment",
    "guidance",
    "footnote",
)


def _needs_narrative_text(query: str) -> bool:
    """Return True if the question likely requires qualitative 10-K/10-Q prose."""
    lowered = query.lower()
    return any(keyword in lowered for keyword in _NARRATIVE_KEYWORDS)


def _default_fetch_xbrl(
    ticker: str,
    year: int | None,
    document_type: str,
    settings: Settings,
) -> list[dict[str, Any]]:
    """Fetch official SEC XBRL companyfacts summaries for a ticker."""
    with EdgarClient(user_agent=settings.sec_user_agent) as edgar:
        facts = edgar.get_company_facts(ticker)
    return extract_xbrl_documents(
        facts_json=facts,
        ticker=ticker,
        year=year,
        document_type=document_type,
    )


def _message_text(message: Any) -> str:
    """Extract readable text from an LLM response."""
    content = message.content if hasattr(message, "content") else message

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(parts)

    return str(content)


def _source_label(document: dict[str, Any]) -> str:
    """Build a consistent citation label from Pinecone metadata."""
    metadata = document.get("metadata", {})

    ticker = metadata.get("company_ticker", "UNKNOWN")
    year = metadata.get("year", "UNKNOWN")
    doc_type = metadata.get("document_type", "UNKNOWN")
    section = metadata.get("section", "General")

    return f"{ticker} | {year} | {doc_type} | {section}"


def build_agent(
    settings: Settings | None = None,
    store: PineconeVectorStore | None = None,
    planner: Any | None = None,
    answer_llm: Any | None = None,
    auto_ingest: bool = True,
    ingest_fn: Callable[..., list[Any]] | None = None,
    xbrl_fn: Callable[..., list[dict[str, Any]]] | None = None,
    background_ingest: bool = True,
):
    """Build and compile the financial analysis LangGraph workflow."""

    cfg = settings or get_settings()

    configure_langsmith(cfg)

    if planner is None or answer_llm is None:
        if not cfg.groq_api_key:
            raise ValueError("GROQ_API_KEY is missing from your .env file.")

        llm = ChatGroq(
            model=cfg.groq_model,
            api_key=cfg.groq_api_key,
            temperature=0,
        )

        if planner is None:
            planner = llm.with_structured_output(QueryPlan)

        if answer_llm is None:
            answer_llm = llm

    vector_store = store or PineconeVectorStore(settings=cfg)
    can_auto_ingest = auto_ingest and (
        ingest_fn is not None or isinstance(vector_store, PineconeVectorStore)
    )
    can_xbrl = xbrl_fn is not None or isinstance(vector_store, PineconeVectorStore)
    edgar_ingest = ingest_fn or ingest_from_edgar
    xbrl_fetcher = xbrl_fn or _default_fetch_xbrl
    attempted_ingestions: set[tuple[str, str]] = set()

    def plan_query(state: AgentState) -> dict[str, Any]:
        """Understand the question and extract its financial targets."""

        response = planner.invoke(
            [
                SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                HumanMessage(content=state["query"]),
            ]
        )

        if isinstance(response, dict):
            plan = QueryPlan.model_validate(response)
        else:
            plan = response

        return {
            "intent": plan.intent,
            "targets": [
                target.model_dump(exclude_none=True)
                for target in plan.targets
            ],
        }

    def retrieve_context(state: AgentState) -> dict[str, Any]:
        """Retrieve relevant chunks using Pinecone metadata filters."""

        targets = state.get("targets", [])
        documents: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        search_targets = targets or [{}]

        for target in search_targets:
            filters: dict[str, Any] = {}

            if target.get("ticker"):
                filters["company_ticker"] = target["ticker"].upper()

            if target.get("year"):
                filters["year"] = int(target["year"])

            if target.get("document_type"):
                filters["document_type"] = target["document_type"].upper()

            matches = vector_store.query(
                query_text=state["query"],
                top_k=5,
                filters=filters or None,
            )

            if not matches and target.get("ticker"):
                ticker = str(target["ticker"]).upper()
                doc_type = str(target.get("document_type") or "10-K").upper()
                key = (ticker, doc_type)

                xbrl_docs: list[dict[str, Any]] = []
                if can_xbrl:
                    try:
                        xbrl_docs = xbrl_fetcher(
                            ticker=ticker,
                            year=target.get("year"),
                            document_type=doc_type,
                            settings=cfg,
                        )
                    except Exception:
                        logger.warning(
                            "XBRL lookup failed for %s (%s); falling back to EDGAR ingestion.",
                            ticker,
                            doc_type,
                            exc_info=True,
                        )

                if xbrl_docs and not _needs_narrative_text(state["query"]):
                    matches = xbrl_docs
                    if can_auto_ingest and background_ingest and key not in attempted_ingestions:
                        attempted_ingestions.add(key)

                        def _bg_ingest(
                            t: str = ticker,
                            dt: str = doc_type,
                        ) -> None:
                            try:
                                edgar_ingest(
                                    ticker=t,
                                    form_types=(dt,),
                                    limit=2,
                                    store=vector_store,
                                    settings=cfg,
                                )
                            except Exception:
                                logger.warning(
                                    "Background ingestion failed for %s (%s).",
                                    t,
                                    dt,
                                    exc_info=True,
                                )

                        threading.Thread(target=_bg_ingest, daemon=True).start()
                elif can_auto_ingest and key not in attempted_ingestions:
                    attempted_ingestions.add(key)
                    try:
                        logger.info("Auto-ingesting %s (%s) from SEC EDGAR.", ticker, doc_type)
                        ingested = edgar_ingest(
                            ticker=ticker,
                            form_types=(doc_type,),
                            limit=2,
                            store=vector_store,
                            settings=cfg,
                        )
                        if ingested:
                            matches = vector_store.query(
                                query_text=state["query"],
                                top_k=5,
                                filters=filters or None,
                            )
                    except Exception:
                        logger.warning(
                            "Auto-ingestion failed for %s (%s); continuing without it.",
                            ticker,
                            doc_type,
                            exc_info=True,
                        )
                    if xbrl_docs:
                        matches = [*xbrl_docs, *matches]
                elif xbrl_docs:
                    matches = xbrl_docs

            for match in matches:
                document_id = str(match.get("id", ""))

                if document_id not in seen_ids:
                    seen_ids.add(document_id)
                    documents.append(match)

        return {"retrieved_docs": documents}

    def generate_answer(state: AgentState) -> dict[str, Any]:
        """Generate a grounded response with source citations."""

        documents = state.get("retrieved_docs", [])

        if not documents:
            return {
                "answer": (
                    "I could not find relevant financial documents in the "
                    "knowledge base. Please ingest the required SEC filings "
                    "before asking this question."
                ),
                "citations": [],
            }

        citations = list(dict.fromkeys(
            _source_label(document) for document in documents
        ))

        context_parts = []

        for document in documents:
            label = _source_label(document)
            text = document.get("text", "")

            context_parts.append(
                f"Source: [{label}]\n"
                f"Content:\n{text}"
            )

        context = "\n\n---\n\n".join(context_parts)

        user_message = f"""
User question:
{state["query"]}

Detected intent:
{state.get("intent", "unknown")}

Retrieved financial documents:
{context}

Available citation labels:
{citations}

Answer the question using the retrieved documents.
Include the appropriate citation labels inline.
"""

        response = answer_llm.invoke(
            [
                SystemMessage(content=ANSWER_SYSTEM_PROMPT),
                HumanMessage(content=user_message),
            ]
        )

        return {
            "answer": _message_text(response),
            "citations": citations,
        }

    workflow = StateGraph(AgentState)

    workflow.add_node("plan_query", plan_query)
    workflow.add_node("retrieve_context", retrieve_context)
    workflow.add_node("generate_answer", generate_answer)

    workflow.add_edge(START, "plan_query")
    workflow.add_edge("plan_query", "retrieve_context")
    workflow.add_edge("retrieve_context", "generate_answer")
    workflow.add_edge("generate_answer", END)

    return workflow.compile()