"""SEC EDGAR API client for fetching corporate 10-K and 10-Q filings."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession}/{doc}"
SEC_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

CORE_XBRL_METRICS: dict[str, tuple[str, ...]] = {
    "Total Revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ),
    "Gross Profit": ("GrossProfit",),
    "Operating Income": ("OperatingIncomeLoss",),
    "Net Income": ("NetIncomeLoss", "ProfitLoss"),
    "Total Assets": ("Assets",),
    "Total Liabilities": ("Liabilities",),
    "Short-Term / Current Debt": (
        "LongTermDebtCurrent",
        "DebtCurrent",
        "ShortTermBorrowings",
        "CommercialPaper",
        "OtherShortTermBorrowings",
    ),
    "Long-Term Debt": (
        "LongTermDebtNoncurrent",
        "LongTermDebt",
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebtAndFinanceLeaseObligationsNoncurrent",
    ),
    "Stockholders' Equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "Cash & Cash Equivalents": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ),
    "Operating Cash Flow": ("NetCashProvidedByUsedInOperatingActivities",),
}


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
        self._companies: list[tuple[str, str, str]] | None = None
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

    def _load_companies(self) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
        """Load and cache ticker->CIK mappings and company titles from SEC EDGAR."""
        if self._ticker_to_cik is None or self._companies is None:
            data = self._get(SEC_TICKERS_URL).json()
            ticker_map: dict[str, str] = {}
            companies: list[tuple[str, str, str]] = []
            for entry in data.values():
                ticker = str(entry["ticker"]).upper()
                cik = str(entry["cik_str"]).zfill(10)
                title = str(entry.get("title", ""))
                ticker_map[ticker] = cik
                companies.append((ticker, cik, title))
            self._ticker_to_cik = ticker_map
            self._companies = companies
        return self._ticker_to_cik, self._companies

    def lookup_cik(self, ticker: str) -> str:
        """Resolve a stock ticker (e.g. 'MSFT') to a 10-digit zero-padded CIK."""
        normalized = ticker.strip().upper()
        ticker_map, _ = self._load_companies()
        if normalized not in ticker_map:
            raise KeyError(f"Ticker '{normalized}' not found in SEC EDGAR company_tickers.json")
        return ticker_map[normalized]

    def resolve_ticker(
        self,
        ticker: str | None = None,
        company_name: str | None = None,
    ) -> str | None:
        """Resolve a ticker or company name (e.g. 'Getty Images') to its official SEC ticker."""
        ticker_map, companies = self._load_companies()
        if ticker:
            norm_ticker = ticker.strip().upper()
            if norm_ticker in ticker_map:
                return norm_ticker

        query_name = (company_name or "").strip()
        if not query_name:
            return None

        target_norm = _normalize_company_name(query_name)
        if not target_norm:
            return None

        exact_matches: list[str] = []
        prefix_matches: list[tuple[int, str]] = []
        contains_matches: list[tuple[int, str]] = []
        word_pattern = re.compile(rf"\b{re.escape(target_norm)}\b")

        for sec_ticker, _cik, title in companies:
            title_norm = _normalize_company_name(title)
            if title_norm == target_norm:
                exact_matches.append(sec_ticker)
            elif title_norm.startswith(target_norm + " "):
                prefix_matches.append((len(title_norm), sec_ticker))
            elif word_pattern.search(title_norm):
                contains_matches.append((len(title_norm), sec_ticker))

        if exact_matches:
            return exact_matches[0]
        if prefix_matches:
            prefix_matches.sort(key=lambda item: item[0])
            return prefix_matches[0][1]
        if contains_matches:
            contains_matches.sort(key=lambda item: item[0])
            return contains_matches[0][1]
        return None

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
        report_dates = recent.get("reportDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        target_forms = {f.upper() for f in form_types}

        results: list[FilingMetadata] = []
        cik_int = str(int(cik))
        for idx, (form, fdate, acc, doc) in enumerate(
            zip(forms, dates, accessions, primary_docs, strict=False)
        ):
            if str(form).upper() not in target_forms:
                continue
            acc_clean = str(acc).replace("-", "")
            url = SEC_ARCHIVES_URL.format(cik_int=cik_int, accession=acc_clean, doc=doc)
            rdate = str(report_dates[idx]).strip() if idx < len(report_dates) else ""
            year_source = rdate if len(rdate) >= 4 and rdate[:4].isdigit() else str(fdate)
            year = int(year_source[:4])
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

    def get_company_facts(self, ticker: str) -> dict[str, Any]:
        """Fetch structured XBRL companyfacts JSON for `ticker` from SEC EDGAR."""
        cik = self.lookup_cik(ticker)
        return self._get(SEC_COMPANY_FACTS_URL.format(cik=cik)).json()


_LEGAL_SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "ltd",
    "limited",
    "llc",
    "lp",
    "plc",
    "holdings",
    "holding",
    "group",
    "the",
    "nv",
    "sa",
    "ag",
    "md",
    "de",
}


def _normalize_company_name(name: str) -> str:
    """Normalize punctuation and common corporate suffixes for fuzzy title matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    tokens = [tok for tok in cleaned.split() if tok not in _LEGAL_SUFFIXES]
    return " ".join(tokens)


def _format_usd(val: float | int) -> str:
    """Format a dollar value cleanly in both raw USD and billions/millions."""
    num = float(val)
    abs_num = abs(num)
    sign = "-" if num < 0 else ""
    if abs_num >= 1_000_000_000:
        return f"{sign}${abs_num:,.0f} ({sign}${abs_num / 1_000_000_000:.2f}B)"
    if abs_num >= 1_000_000:
        return f"{sign}${abs_num:,.0f} ({sign}${abs_num / 1_000_000:.2f}M)"
    return f"{sign}${abs_num:,.0f}"


def _entry_year(entry: dict[str, Any]) -> int | None:
    """Extract the calendar/fiscal year from an XBRL fact entry."""
    end = str(entry.get("end", ""))
    if len(end) >= 4 and end[:4].isdigit():
        return int(end[:4])
    fy = entry.get("fy")
    return int(fy) if isinstance(fy, int) else None


def extract_xbrl_documents(
    facts_json: dict[str, Any],
    ticker: str,
    year: int | None = None,
    document_type: str = "10-K",
    max_years: int = 4,
) -> list[dict[str, Any]]:
    """Convert SEC XBRL companyfacts JSON into citation-ready financial summary docs."""
    normalized_ticker = ticker.strip().upper()
    target_doc = document_type.strip().upper()
    us_gaap = facts_json.get("facts", {}).get("us-gaap", {})
    if not us_gaap:
        return []

    entity_name = str(facts_json.get("entityName", normalized_ticker))
    cik = str(facts_json.get("cik", "")).zfill(10)
    allowed_forms = {"10-K", "10-K/A"} if target_doc == "10-K" else {"10-Q", "10-Q/A"}

    # Map: {year: {metric_name: best_entry}}
    by_year: dict[int, dict[str, dict[str, Any]]] = {}

    for metric_name, candidate_tags in CORE_XBRL_METRICS.items():
        for tag in candidate_tags:
            tag_data = us_gaap.get(tag)
            if not tag_data:
                continue
            units = tag_data.get("units", {})
            entries = units.get("USD") or next(iter(units.values()), [])
            found_any = False

            for entry in entries:
                form = str(entry.get("form", "")).upper()
                if form not in allowed_forms:
                    continue
                if target_doc == "10-K" and entry.get("fp") not in (None, "FY"):
                    continue

                entry_yr = _entry_year(entry)
                if entry_yr is None:
                    continue
                if year is not None and entry_yr != int(year):
                    continue

                year_bucket = by_year.setdefault(entry_yr, {})
                prev = year_bucket.get(metric_name)
                filed = str(entry.get("filed", ""))
                # Prefer the most recently filed value per (year, metric).
                if prev is None or filed >= str(prev.get("filed", "")):
                    year_bucket[metric_name] = entry
                    found_any = True

            if found_any:
                break

    selected_years = sorted(by_year.keys(), reverse=True)[:max_years]
    docs: list[dict[str, Any]] = []
    for yr in selected_years:
        metrics = by_year[yr]
        if not metrics:
            continue
        lines = [
            f"{entity_name} ({normalized_ticker}) — Official SEC XBRL {target_doc} Facts ({yr})",
            "",
            "| Metric | Value | Form | Period End | Filed |",
            "| --- | --- | --- | --- | --- |",
        ]
        for metric_name, entry in metrics.items():
            val_str = _format_usd(entry["val"])
            lines.append(
                f"| {metric_name} | {val_str} | {entry.get('form', target_doc)} "
                f"| {entry.get('end', '')} | {entry.get('filed', '')} |"
            )
        docs.append(
            {
                "id": f"xbrl_{normalized_ticker}_{yr}_{target_doc}",
                "score": 1.0,
                "text": "\n".join(lines),
                "metadata": {
                    "company_ticker": normalized_ticker,
                    "year": yr,
                    "document_type": target_doc,
                    "section": "SEC XBRL Financial Facts",
                    "source": f"sec_xbrl:{normalized_ticker}:{cik}",
                },
            }
        )
    return docs
