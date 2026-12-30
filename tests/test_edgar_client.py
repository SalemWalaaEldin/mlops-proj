"""Unit tests for the SEC EDGAR client using mocked HTTP responses."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from src.ingestion.edgar_client import EdgarClient, extract_xbrl_documents


def _mock_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("company_tickers.json"):
            return httpx.Response(
                200,
                json={
                    "0": {"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"},
                },
            )
        if "CIK0000789019.json" in url:
            return httpx.Response(
                200,
                json={
                    "filings": {
                        "recent": {
                            "form": ["8-K", "10-K", "10-Q"],
                            "filingDate": ["2025-02-01", "2024-07-30", "2024-04-25"],
                            "accessionNumber": [
                                "0000950170-25-000001",
                                "0000950170-24-087843",
                                "0000950170-24-048000",
                            ],
                            "primaryDocument": ["f8k.htm", "msft-20240630.htm", "msft-q3.htm"],
                        }
                    }
                },
            )
        if "msft-20240630.htm" in url:
            return httpx.Response(200, content=b"<html><body>Microsoft 10-K</body></html>")
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_edgar_requires_email_in_user_agent() -> None:
    """SEC fair-access header validation must reject agents without an email."""
    with pytest.raises(ValueError, match="contact email"):
        EdgarClient(user_agent="NoEmailAgent")


def test_lookup_list_and_download_filing(tmp_path: Path) -> None:
    """EdgarClient should resolve CIK, filter 10-K/10-Q filings, and save locally."""
    client = httpx.Client(transport=_mock_transport())
    with EdgarClient(
        user_agent="FinAgentTest test@example.com",
        min_request_interval=0.0,
        http_client=client,
    ) as edgar:
        assert edgar.lookup_cik("msft") == "0000789019"
        filings = edgar.list_filings("MSFT", form_types=("10-K",), limit=2)
        assert len(filings) == 1
        assert filings[0].year == 2024
        assert filings[0].form_type == "10-K"

        saved_path = edgar.download_filing(filings[0], output_dir=tmp_path)
        assert saved_path.exists()
        assert "Microsoft 10-K" in saved_path.read_text(encoding="utf-8")


def test_get_company_facts_and_extract_xbrl_documents() -> None:
    """XBRL companyfacts should extract clean annual Markdown tables with citations."""
    sample_facts = {
        "cik": 1318605,
        "entityName": "Tesla, Inc.",
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "val": 97690000000,
                                "form": "10-K",
                                "fp": "FY",
                                "end": "2024-12-31",
                                "filed": "2025-01-30",
                            },
                            {
                                "val": 25184000000,
                                "form": "10-Q",
                                "fp": "Q1",
                                "end": "2024-03-31",
                                "filed": "2024-04-24",
                            },
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "val": 7153000000,
                                "form": "10-K",
                                "fp": "FY",
                                "end": "2024-12-31",
                                "filed": "2025-01-30",
                            }
                        ]
                    }
                },
            }
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 1318605, "ticker": "TSLA"}})
        if "CIK0001318605.json" in url:
            return httpx.Response(200, json=sample_facts)
        return httpx.Response(404)

    with EdgarClient(
        user_agent="FinAgentTest test@example.com",
        min_request_interval=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    ) as edgar:
        facts = edgar.get_company_facts("tsla")

    docs = extract_xbrl_documents(facts, ticker="TSLA", year=2024, document_type="10-K")
    assert len(docs) == 1
    assert docs[0]["metadata"]["company_ticker"] == "TSLA"
    assert docs[0]["metadata"]["section"] == "SEC XBRL Financial Facts"
    assert "$97.69B" in docs[0]["text"]
    assert "$7.15B" in docs[0]["text"]
    assert "2024-03-31" not in docs[0]["text"]


def test_resolve_ticker_by_company_name_and_wrong_ticker_fallback() -> None:
    """resolve_ticker should map 'Getty Images' -> 'GETYQ' even if guessed ticker is wrong."""

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("company_tickers.json"):
            return httpx.Response(
                200,
                json={
                    "0": {"cik_str": 1052752, "ticker": "GTY", "title": "GETTY REALTY CORP /MD/"},
                    "1": {
                        "cik_str": 1898496,
                        "ticker": "GETYQ",
                        "title": "Getty Images Holdings, Inc.",
                    },
                    "2": {"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"},
                },
            )
        return httpx.Response(404)

    with EdgarClient(
        user_agent="FinAgentTest test@example.com",
        min_request_interval=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    ) as edgar:
        assert edgar.resolve_ticker(company_name="Getty Images") == "GETYQ"
        assert edgar.resolve_ticker(ticker="GETY", company_name="Getty Images") == "GETYQ"
        assert edgar.resolve_ticker(ticker="msft") == "MSFT"
        assert edgar.resolve_ticker(company_name="Nonexistent Fictional Corp") is None


def test_list_filings_prefers_report_date_over_filing_date() -> None:
    """A FY2025 10-K filed in Jan 2026 should be labeled year=2025 via reportDate."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 1318605, "ticker": "TSLA"}})
        if "CIK0001318605.json" in url:
            return httpx.Response(
                200,
                json={
                    "filings": {
                        "recent": {
                            "form": ["10-K", "10-K"],
                            "filingDate": ["2026-01-29", "2025-01-30"],
                            "reportDate": ["2025-12-31", ""],
                            "accessionNumber": ["0001628280-26-000001", "0001628280-25-000001"],
                            "primaryDocument": ["tsla-20251231.htm", "tsla-20241231.htm"],
                        }
                    }
                },
            )
        return httpx.Response(404)

    with EdgarClient(
        user_agent="FinAgentTest test@example.com",
        min_request_interval=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    ) as edgar:
        filings = edgar.list_filings("TSLA", form_types=("10-K",), limit=2)

    assert [f.year for f in filings] == [2025, 2025]
    assert filings[0].filing_date == "2026-01-29"
