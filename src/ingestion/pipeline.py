"""End-to-end document ingestion helper connecting parsing, chunking, and Pinecone upsert."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config import Settings, get_settings
from src.indexing.pinecone_store import PineconeVectorStore
from src.ingestion.chunker import chunk_document
from src.ingestion.edgar_client import EdgarClient
from src.ingestion.parser import parse_file


@dataclass(frozen=True)
class IngestionResult:
    """Summary of an ingested and indexed financial document."""

    ticker: str
    year: int
    document_type: str
    source_path: str
    page_count: int
    used_ocr: bool
    chunk_count: int
    upserted_count: int


def ingest_local_file(
    file_path: Path | str,
    company_ticker: str,
    year: int,
    document_type: str,
    store: PineconeVectorStore | None = None,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
    settings: Settings | None = None,
) -> IngestionResult:
    """Parse, chunk, and upsert a local PDF/HTML financial filing into Pinecone."""
    cfg = settings or get_settings()
    vector_store = store or PineconeVectorStore(settings=cfg)
    parsed = parse_file(file_path)
    chunks = chunk_document(
        text=parsed.text,
        company_ticker=company_ticker,
        year=year,
        document_type=document_type,
        source=parsed.source,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    upserted = vector_store.upsert_chunks(chunks)
    return IngestionResult(
        ticker=company_ticker.strip().upper(),
        year=int(year),
        document_type=document_type.strip().upper(),
        source_path=parsed.source,
        page_count=parsed.page_count,
        used_ocr=parsed.used_ocr,
        chunk_count=len(chunks),
        upserted_count=upserted,
    )


def ingest_from_edgar(
    ticker: str,
    form_types: tuple[str, ...] = ("10-K",),
    limit: int = 2,
    output_dir: Path | str = "data/raw",
    store: PineconeVectorStore | None = None,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
    settings: Settings | None = None,
) -> list[IngestionResult]:
    """Fetch recent filings from SEC EDGAR and index them into Pinecone."""
    cfg = settings or get_settings()
    vector_store = store or PineconeVectorStore(settings=cfg)
    results: list[IngestionResult] = []
    with EdgarClient(user_agent=cfg.sec_user_agent) as edgar:
        filings = edgar.list_filings(ticker=ticker, form_types=form_types, limit=limit)
        for filing in filings:
            local_path = edgar.download_filing(filing, output_dir=output_dir)
            results.append(
                ingest_local_file(
                    file_path=local_path,
                    company_ticker=filing.ticker,
                    year=filing.year,
                    document_type=filing.form_type,
                    store=vector_store,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    settings=cfg,
                )
            )
    return results
