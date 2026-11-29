"""Unit tests for the SEC EDGAR client using mocked HTTP responses."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from src.ingestion.edgar_client import EdgarClient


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
