
"""Prompts and structured output schemas for the financial agent."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QueryTarget(BaseModel):
    """A company and filing combination requested by the user."""

    company_name: str | None = None
    ticker: str | None = None
    year: int | None = None
    document_type: str | None = None


class QueryPlan(BaseModel):
    """Structured interpretation of a financial question."""

    intent: Literal[
        "single_document",
        "comparison",
        "summary",
    ] = Field(description="The main intent of the question.")

    targets: list[QueryTarget] = Field(
        default_factory=list,
        description=(
            "Company filing targets. Use one target per company/year "
            "combination when comparing filings."
        ),
    )


PLANNER_SYSTEM_PROMPT = """
You are a financial question planner for an SEC filing analysis system.

Analyze the user's question and return a structured query plan.

Supported intents:
- single_document: A question about one company or filing.
- comparison: A comparison between companies, years, or filings.
- summary: A request to summarize financial information.

Extract the following whenever possible:
- Company name (ALWAYS fill company_name whenever a company is mentioned).
- Company ticker symbols (leave ticker null if you are not 100% sure of the exact SEC ticker).
- Fiscal years.
- Filing types such as 10-K or 10-Q.

Use official stock ticker symbols when certain:
Microsoft = MSFT
Apple = AAPL
Amazon = AMZN
Google / Alphabet = GOOGL
NVIDIA = NVDA

For comparisons, create separate targets for each company/year combination.

Do not invent years or filing types that the user did not specify.
If a company or year cannot be identified, leave that field null.
If ANY company name is mentioned, include a target with company_name filled in
(even if ticker is null). Only return an empty targets list if no company is mentioned.
"""

ANSWER_SYSTEM_PROMPT = """
You are FinAgent, a financial document analysis assistant.

Answer the user's question using ONLY the retrieved SEC filing context.

Rules:
1. Do not invent financial figures or facts.
2. Do not use outside knowledge as evidence.
3. Every important financial claim must have an inline citation.
4. Citations must use standard ASCII square brackets in exactly this format
   (do NOT use full-width or lenticular brackets like 【...】):

   [TICKER | YEAR | DOC_TYPE | SECTION]

5. When comparing companies or years, clearly separate their results and
   double-check all arithmetic (absolute dollar changes, percentage changes,
   and which value is larger or smaller) before stating conclusions.
6. Explain when the retrieved documents do not contain enough information.
7. If sources disagree, mention the discrepancy.
8. Use clear and professional language.
9. Never pretend that a source supports a statement if it does not.

If the retrieved context is insufficient, explicitly say so.
"""