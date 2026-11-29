"""SEC EDGAR API client for fetching corporate 10-K and 10-Q filings."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import httpx

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession}/{doc}"


@dataclass(frozen=True)
class FilingMetadata:
    """Metadata describing a single SEC filing available on EDGAR."""

    ticker: str
    cik: str
    form_type: str
    filing_date: str
    year: int
    accession_number: str
    primary_document: str
    url: str


class EdgarClient:
    """Rate-limited client for SEC EDGAR submissions and filing downloads."""

    def __init__(
        self,
        user_agent: str,
        min_request_interval: float = 0.12,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC_USER_AGENT must include a contact email (e.g. 'AppName user@domain.com')."
            )
        self.user_agent = user_agent
        self.min_request_interval = min_request_interval
        self._last_request_ts = 0.0
        self._ticker_to_cik: dict[str, str] | None = None
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            headers={
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
            timeout=30.0,
            follow_redirects=True,
        )

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)
        self._last_request_ts = time.monotonic()

    def _get(self, url: str) -> httpx.Response:
        self._throttle()
        response = self._client.get(url)
        response.raise_for_status()
        return response

    def lookup_cik(self, ticker: str) -> str:
        """Resolve a stock ticker (e.g. 'MSFT') to a 10-digit zero-padded CIK."""
        normalized = ticker.strip().upper()
        if self._ticker_to_cik is None:
            data = self._get(SEC_TICKERS_URL).json()
            self._ticker_to_cik = {
                str(entry["ticker"]).upper(): str(entry["cik_str"]).zfill(10)
                for entry in data.values()
            }
        if normalized not in self._ticker_to_cik:
            raise KeyError(f"Ticker '{normalized}' not found in SEC EDGAR company_tickers.json")
        return self._ticker_to_cik[normalized]

    def list_filings(
        self,
        ticker: str,
        form_types: tuple[str, ...] = ("10-K", "10-Q"),
        limit: int = 4,
    ) -> list[FilingMetadata]:
        """Return recent SEC filings for `ticker` matching `form_types`."""
        normalized_ticker = ticker.strip().upper()
        cik = self.lookup_cik(normalized_ticker)
        submissions = self._get(SEC_SUBMISSIONS_URL.format(cik=cik)).json()
        recent = submissions.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        target_forms = {f.upper() for f in form_types}

        results: list[FilingMetadata] = []
        cik_int = str(int(cik))
        for form, fdate, acc, doc in zip(forms, dates, accessions, primary_docs, strict=False):
            if str(form).upper() not in target_forms:
                continue
            acc_clean = str(acc).replace("-", "")
            url = SEC_ARCHIVES_URL.format(cik_int=cik_int, accession=acc_clean, doc=doc)
            year = int(str(fdate)[:4])
            results.append(
                FilingMetadata(
                    ticker=normalized_ticker,
                    cik=cik,
                    form_type=str(form).upper(),
                    filing_date=str(fdate),
                    year=year,
                    accession_number=str(acc),
                    primary_document=str(doc),
                    url=url,
                )
            )
            if len(results) >= limit:
                break
        return results

    def download_filing(
        self,
        filing: FilingMetadata,
        output_dir: Path | str = "data/raw",
        overwrite: bool = False,
    ) -> Path:
        """Download a filing's primary document to `data/raw/{TICKER}/...`."""
        suffix = Path(filing.primary_document).suffix or ".html"
        safe_form = filing.form_type.replace("/", "-")
        target_dir = Path(output_dir) / filing.ticker
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"{filing.year}_{safe_form}_{filing.accession_number}{suffix}"

        if out_path.exists() and not overwrite:
            return out_path

        response = self._get(filing.url)
        out_path.write_bytes(response.content)
        return out_path
