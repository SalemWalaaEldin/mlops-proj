"""Context-aware, table-preserving semantic chunker for financial filings."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Risk Factors", re.compile(r"\b(item\s+1a\.?|risk\s+factors)\b", re.IGNORECASE)),
    (
        "MD&A",
        re.compile(
            r"\b(item\s+7\.?|management'?s\s+discussion\s+and\s+analysis)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Income Statement",
        re.compile(
            r"\b(statements?\s+of\s+(operations|income|earnings)|income\s+statements?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Balance Sheet",
        re.compile(
            r"\b(balance\s+sheets?|statements?\s+of\s+financial\s+position)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Cash Flows",
        re.compile(r"\b(statements?\s+of\s+cash\s+flows?)\b", re.IGNORECASE),
    ),
    (
        "Financial Notes",
        re.compile(r"\b(notes?\s+to\s+(consolidated\s+)?financial\s+statements)\b", re.IGNORECASE),
    ),
]


@dataclass(frozen=True)
class DocumentChunk:
    """A single text chunk with financial filing metadata."""

    text: str
    company_ticker: str
    year: int
    document_type: str
    section: str
    source: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


def detect_section(block: str, current_section: str = "General") -> str:
    """Detect whether a block starts or references a major financial filing section."""
    head = block[:240]
    for section_name, pattern in SECTION_PATTERNS:
        if pattern.search(head):
            return section_name
    return current_section


def _split_blocks(text: str) -> list[tuple[str, str]]:
    """Split text into ('table', block) and ('prose', block) segments."""
    lines = text.splitlines()
    blocks: list[tuple[str, str]] = []
    prose_buf: list[str] = []
    table_buf: list[str] = []

    def flush_prose() -> None:
        nonlocal prose_buf
        joined = "\n".join(prose_buf).strip()
        if joined:
            for para in re.split(r"\n{2,}", joined):
                cleaned = para.strip()
                if cleaned:
                    blocks.append(("prose", cleaned))
        prose_buf = []

    def flush_table() -> None:
        nonlocal table_buf
        joined = "\n".join(table_buf).strip()
        if joined:
            blocks.append(("table", joined))
        table_buf = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            if prose_buf:
                flush_prose()
            table_buf.append(stripped)
        else:
            if table_buf:
                flush_table()
            prose_buf.append(line)

    if table_buf:
        flush_table()
    if prose_buf:
        flush_prose()
    return blocks


def _split_sentences(paragraph: str) -> list[str]:
    """Split prose on sentence boundaries without breaking decimal numbers."""
    parts = re.split(r"(?<!\d)(?<=[.!?])\s+(?=[A-Z0-9(\"'$])", paragraph)
    return [p.strip() for p in parts if p.strip()]


def _split_oversized_table(table_text: str, max_chars: int) -> list[str]:
    """Split a large Markdown table strictly between complete rows, repeating its header."""
    rows = [r for r in table_text.splitlines() if r.strip()]
    if len(rows) <= 3 or len(table_text) <= max_chars:
        return [table_text]

    header = rows[:2]
    header_len = sum(len(h) + 1 for h in header)
    chunks: list[str] = []
    current = list(header)
    cur_len = header_len

    for row in rows[2:]:
        row_len = len(row) + 1
        if len(current) > 2 and cur_len + row_len > max_chars:
            chunks.append("\n".join(current))
            current = list(header) + [row]
            cur_len = header_len + row_len
        else:
            current.append(row)
            cur_len += row_len

    if len(current) > 2:
        chunks.append("\n".join(current))
    return chunks


def _pack_prose(
    sentences: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Pack sentences into chunks up to `chunk_size` with sentence-level overlap."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        add_len = len(sent) + (1 if current else 0)
        if current and current_len + add_len > chunk_size:
            chunks.append(" ".join(current))
            overlap_sents: list[str] = []
            overlap_len = 0
            for prev in reversed(current):
                if overlap_len + len(prev) + 1 > chunk_overlap:
                    break
                overlap_sents.insert(0, prev)
                overlap_len += len(prev) + 1
            current = overlap_sents
            current_len = sum(len(s) for s in current) + max(0, len(current) - 1)

        current.append(sent)
        current_len += len(sent) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))
    return chunks


_EXHIBIT_BOILERPLATE_RE = re.compile(
    r"incorporated\s+(?:herein\s+)?by\s+reference\s+to\s+exhibit",
    re.IGNORECASE,
)


def _is_exhibit_boilerplate(text: str) -> bool:
    """Return True for Exhibit Index rows that pollute financial RAG retrieval."""
    return bool(_EXHIBIT_BOILERPLATE_RE.search(text))


def chunk_document(
    text: str,
    company_ticker: str,
    year: int,
    document_type: str,
    source: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
    max_table_chars: int = 2000,
) -> list[DocumentChunk]:
    """Chunk parsed financial text while preserving sentences, tables, and section metadata."""
    if not text or not text.strip():
        return []

    ticker = company_ticker.strip().upper()
    doc_type = document_type.strip().upper()
    blocks = _split_blocks(text)

    raw_chunks: list[tuple[str, str]] = []
    current_section = "General"
    prose_sentences: list[str] = []

    def flush_prose_sentences() -> None:
        nonlocal prose_sentences
        if not prose_sentences:
            return
        for chunk_text in _pack_prose(prose_sentences, chunk_size, chunk_overlap):
            raw_chunks.append((current_section, chunk_text))
        prose_sentences = []

    for kind, block in blocks:
        detected = detect_section(block, current_section)
        if detected != current_section:
            flush_prose_sentences()
            current_section = detected

        if kind == "table":
            flush_prose_sentences()
            if _is_exhibit_boilerplate(block):
                continue
            for table_part in _split_oversized_table(block, max_table_chars):
                raw_chunks.append((current_section, table_part))
        else:
            kept_sentences = [
                s for s in _split_sentences(block) if not _is_exhibit_boilerplate(s)
            ]
            prose_sentences.extend(kept_sentences)

    flush_prose_sentences()

    result: list[DocumentChunk] = []
    for idx, (section, chunk_text) in enumerate(raw_chunks):
        metadata: dict[str, Any] = {
            "company_ticker": ticker,
            "year": int(year),
            "document_type": doc_type,
            "section": section,
            "source": source,
            "chunk_index": idx,
        }
        result.append(
            DocumentChunk(
                text=chunk_text,
                company_ticker=ticker,
                year=int(year),
                document_type=doc_type,
                section=section,
                source=source,
                chunk_index=idx,
                metadata=metadata,
            )
        )
    return result
