
"""LangGraph workflow for grounded financial document analysis."""

from __future__ import annotations

import logging
import re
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


_SECTION_QUERY_MAP: list[tuple[str, tuple[str, ...]]] = [
    ("Risk Factors", ("risk factor", "risk factors", "item 1a", "key risks", "main risks")),
    ("MD&A", ("md&a", "management's discussion", "management discussion", "item 7")),
    ("Balance Sheet", ("balance sheet",)),
    ("Cash Flows", ("cash flow", "cash flows")),
    ("Income Statement", ("income statement", "statement of operations")),
]


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "compare",
    "company", "corp", "did", "do", "does", "filing", "filings", "for", "from",
    "give", "has", "have", "how", "in", "inc", "info", "information", "is", "it",
    "its", "last", "latest", "list", "me", "much", "of", "on", "or", "recent",
    "report", "reported", "show", "summarize", "summary", "tell", "the", "their",
    "this", "to", "total", "was", "were", "what", "when", "which", "with", "year",
    "years", "10", "10k", "10q", "form",
}


def _extract_search_terms(
    query: str,
    company_name: str | None = None,
    ticker: str | None = None,
) -> list[str]:
    """Extract informative lowercase search terms, stripping filler and company words."""
    ignored = set(_STOP_WORDS)
    for raw in (company_name, ticker):
        if raw:
            compact = re.sub(r"[^a-z0-9]", "", raw.lower())
            if compact:
                ignored.add(compact)
            ignored.update(re.findall(r"[a-z0-9]+", raw.lower()))

    # Normalize '10-k'/'10-q' so they are treated as filing-type boilerplate.
    cleaned = re.sub(r"\b10-[kq]\b", " ", query.lower())
    terms: list[str] = []
    seen: set[str] = set()
    for tok in re.findall(r"[a-z0-9]+", cleaned):
        if len(tok) < 2 or tok in ignored or tok.isdigit() or tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
    return terms


def _rerank_matches(
    matches: list[dict[str, Any]],
    query: str,
    top_k: int,
    company_name: str | None = None,
    ticker: str | None = None,
) -> list[dict[str, Any]]:
    """Rerank dense matches with exact term/phrase overlap and exhibit boilerplate penalty."""
    if not matches:
        return []

    terms = _extract_search_terms(query, company_name=company_name, ticker=ticker)
    phrase = " ".join(terms) if len(terms) >= 2 else ""
    wants_exhibits = "exhibit" in query.lower()

    scored: list[tuple[float, dict[str, Any]]] = []
    for match in matches:
        base = float(match.get("score", 0.0))
        text_lower = str(match.get("text", "")).lower()

        bonus = 0.0
        if terms:
            hits = sum(1 for term in terms if term in text_lower)
            bonus += 0.25 * (hits / len(terms))
        if phrase and phrase in text_lower:
            bonus += 0.20

        penalty = 0.0
        if not wants_exhibits and (
            "incorporated herein by reference to exhibit" in text_lower
            or "incorporated by reference to exhibit" in text_lower
        ):
            penalty = 0.35

        scored.append((base + bonus - penalty, match))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [match for _, match in scored[:top_k]]


def _detect_requested_section(query: str) -> str | None:
    """Map explicit section phrases in the user query to chunker section metadata labels."""
    lowered = query.lower()
    for section_label, phrases in _SECTION_QUERY_MAP:
        if any(phrase in lowered for phrase in phrases):
            return section_label
    return None


def _default_resolve_ticker(
    ticker: str | None,
    company_name: str | None,
    settings: Settings,
) -> str | None:
    """Resolve a ticker or company name via SEC EDGAR company_tickers.json."""
    with EdgarClient(user_agent=settings.sec_user_agent) as edgar:
        return edgar.resolve_ticker(ticker=ticker, company_name=company_name)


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
    ticker_resolver_fn: Callable[..., str | None] | None = None,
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
    can_resolve_ticker = (
        ticker_resolver_fn is not None or isinstance(vector_store, PineconeVectorStore)
    )
    edgar_ingest = ingest_fn or ingest_from_edgar
    xbrl_fetcher = xbrl_fn or _default_fetch_xbrl
    ticker_resolver = ticker_resolver_fn or _default_resolve_ticker
    attempted_ingestions: set[tuple[str, str]] = set()
    xbrl_cache: dict[tuple[str, int | None, str], list[dict[str, Any]]] = {}
    ticker_cache: dict[tuple[str | None, str | None], str | None] = {}
    company_edgar_client: dict[str, EdgarClient] = {}

    def _resolve_target_ticker(
        raw_ticker: str | None,
        company_name: str | None,
    ) -> str | None:
        cache_key = (
            raw_ticker.strip().upper() if raw_ticker else None,
            company_name.strip().lower() if company_name else None,
        )
        if cache_key in ticker_cache:
            return ticker_cache[cache_key]

        if ticker_resolver_fn is not None:
            resolved = ticker_resolver(
                ticker=cache_key[0],
                company_name=company_name,
                settings=cfg,
            )
        else:
            client = company_edgar_client.get("default")
            if client is None:
                client = EdgarClient(user_agent=cfg.sec_user_agent)
                company_edgar_client["default"] = client
            resolved = client.resolve_ticker(
                ticker=cache_key[0],
                company_name=company_name,
            )
        ticker_cache[cache_key] = resolved
        return resolved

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
            raw_ticker = target.get("ticker")
            company_name = target.get("company_name")
            resolved_ticker = str(raw_ticker).strip().upper() if raw_ticker else None

            if can_resolve_ticker and company_name and not resolved_ticker:
                try:
                    resolved_ticker = _resolve_target_ticker(None, str(company_name))
                except Exception:
                    logger.warning(
                        "Failed to resolve SEC ticker for company '%s'.",
                        company_name,
                        exc_info=True,
                    )

            # Never run an unfiltered whole-DB search when a specific company was requested.
            if company_name and not resolved_ticker:
                logger.info(
                    "Skipping unfiltered search for unresolved company '%s'.",
                    company_name,
                )
                continue

            if resolved_ticker:
                filters["company_ticker"] = resolved_ticker

            if target.get("year"):
                filters["year"] = int(target["year"])

            if target.get("document_type"):
                filters["document_type"] = target["document_type"].upper()

            requested_section = _detect_requested_section(state["query"])
            top_k = 8 if requested_section and len(search_targets) == 1 else 5
            is_live_store = isinstance(vector_store, PineconeVectorStore)
            fetch_k = max(top_k, 25) if is_live_store else top_k
            search_terms = _extract_search_terms(
                state["query"],
                company_name=str(company_name) if company_name else None,
                ticker=resolved_ticker,
            )
            search_query = (
                " ".join(search_terms) if is_live_store and search_terms else state["query"]
            )
            query_filters = (
                {**filters, "section": requested_section} if requested_section else dict(filters)
            )

            matches = vector_store.query(
                query_text=search_query,
                top_k=fetch_k,
                filters=query_filters or None,
            )

            # Fallback without section filter if the filing has no chunks tagged with that section.
            if not matches and requested_section:
                matches = vector_store.query(
                    query_text=search_query,
                    top_k=fetch_k,
                    filters=dict(filters) or None,
                )

            matches = _rerank_matches(
                matches,
                state["query"],
                top_k=top_k,
                company_name=str(company_name) if company_name else None,
                ticker=resolved_ticker,
            )

            # If a guessed ticker missed Pinecone and company_name was given, verify via SEC EDGAR.
            if not matches and can_resolve_ticker and company_name:
                try:
                    sec_ticker = _resolve_target_ticker(resolved_ticker, str(company_name))
                except Exception:
                    logger.warning(
                        "Failed to verify SEC ticker for '%s' (%s).",
                        company_name,
                        resolved_ticker,
                        exc_info=True,
                    )
                    sec_ticker = resolved_ticker

                if sec_ticker and sec_ticker != resolved_ticker:
                    logger.info(
                        "Corrected ticker for '%s': %s -> %s",
                        company_name,
                        resolved_ticker,
                        sec_ticker,
                    )
                    resolved_ticker = sec_ticker
                    filters["company_ticker"] = resolved_ticker
                    matches = vector_store.query(
                        query_text=state["query"],
                        top_k=5,
                        filters=filters or None,
                    )

            is_narrative = _needs_narrative_text(state["query"])
            if resolved_ticker:
                ticker = resolved_ticker
                doc_type = str(target.get("document_type") or "10-K").upper()
                target_year = int(target["year"]) if target.get("year") else None
                key = (ticker, doc_type)

                xbrl_docs: list[dict[str, Any]] = []
                if can_xbrl and (not matches or not is_narrative):
                    xbrl_key = (ticker, target_year, doc_type)
                    if xbrl_key in xbrl_cache:
                        xbrl_docs = xbrl_cache[xbrl_key]
                    else:
                        try:
                            xbrl_docs = xbrl_fetcher(
                                ticker=ticker,
                                year=target_year,
                                document_type=doc_type,
                                settings=cfg,
                            )
                            xbrl_cache[xbrl_key] = xbrl_docs
                        except Exception:
                            logger.warning(
                                "XBRL lookup failed for %s (%s); continuing with vector search.",
                                ticker,
                                doc_type,
                                exc_info=True,
                            )

                if matches:
                    if xbrl_docs and not is_narrative:
                        matches = [*xbrl_docs, *matches]
                elif xbrl_docs and not is_narrative:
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