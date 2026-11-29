"""Data ingestion utilities for SEC EDGAR filings, PDFs, HTMLs, and chunking."""

from src.ingestion.chunker import DocumentChunk, chunk_document, detect_section
from src.ingestion.edgar_client import EdgarClient, FilingMetadata, extract_xbrl_documents
from src.ingestion.parser import ParsedDocument, parse_file, parse_html, parse_pdf

__all__ = [
    "DocumentChunk",
    "EdgarClient",
    "FilingMetadata",
    "ParsedDocument",
    "chunk_document",
    "detect_section",
    "extract_xbrl_documents",
    "parse_file",
    "parse_html",
    "parse_pdf",
]
