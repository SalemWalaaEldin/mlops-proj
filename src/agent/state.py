
"""Shared state passed between LangGraph agent nodes."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """Information shared throughout the financial analysis workflow."""

    query: str
    intent: str
    targets: list[dict[str, Any]]
    retrieved_docs: list[dict[str, Any]]
    answer: str
    citations: list[str]