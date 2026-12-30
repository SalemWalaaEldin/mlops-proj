"""HTML and PDF financial document parsing with Markdown table extraction and OCR fallback."""

from __future__ import annotations

import logging
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
import pymupdf
from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParsedDocument:
    """Extracted text content and metadata from a parsed filing."""

    text: str
    source: str
    file_type: str
    page_count: int
    used_ocr: bool = False


def _clean_cell(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip().replace("|", "\\|")


def rows_to_markdown_table(rows: list[list[str | None]]) -> str:
    """Convert a 2D table of cell strings into a Markdown table."""
    cleaned_rows = [[_clean_cell(cell) for cell in row] for row in rows if any(row)]
    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]

    # Collapse spacer columns emitted by SEC HTML colspan/empty cells.
    active_cols = [c for c in range(col_count) if any(row[c] for row in padded)]
    if not active_cols:
        return ""
    compact = [[row[c] for c in active_cols] for row in padded]
    col_count = len(active_cols)

    header = compact[0]
    separator = ["---"] * col_count
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in compact[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _html_table_to_markdown(table_tag: Tag) -> str:
    rows: list[list[str | None]] = []
    for tr in table_tag.find_all("tr"):
        cells = [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(cells)
    return rows_to_markdown_table(rows)


def parse_html(content: str, source: str = "") -> ParsedDocument:
    """Parse an HTML financial filing, preserving tables as Markdown."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(content, "lxml")

    # Remove non-content scripts, styles, and hidden SEC inline-XBRL header tags.
    for tag in soup(["script", "style", "noscript", "ix:header", "ix:hidden"]):
        tag.decompose()
    for hidden in soup.find_all(style=re.compile(r"display\s*:\s*none", re.IGNORECASE)):
        hidden.decompose()

    # Replace leaf HTML tables with Markdown blocks before text extraction.
    for table in soup.find_all("table"):
        if table.find("table") is not None:
            continue
        md_table = _html_table_to_markdown(table)
        replacement = soup.new_string(f"\n\n{md_table}\n\n" if md_table else "\n")
        table.replace_with(replacement)

    raw_text = soup.get_text("\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    normalized = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    return ParsedDocument(
        text=normalized,
        source=source,
        file_type="html",
        page_count=1,
        used_ocr=False,
    )


def _default_ocr_page(page: pymupdf.Page) -> str:
    """Run optional RapidOCR on a rendered PDF page when selectable text is missing."""
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
    except ImportError:
        logger.warning(
            "Scanned PDF page detected, but rapidocr-onnxruntime is not installed. "
            "Install optional extra '.[ocr]' to enable OCR."
        )
        return ""

    pix = page.get_pixmap(dpi=200)
    engine = RapidOCR()
    result, _ = engine(pix.tobytes("png"))
    if not result:
        return ""
    return "\n".join(item[1] for item in result if len(item) > 1)


def parse_pdf(
    path: Path | str,
    ocr_fn: Callable[[pymupdf.Page], str] | None = None,
    min_chars_for_digital: int = 30,
) -> ParsedDocument:
    """Parse a PDF financial report, extracting text, Markdown tables, and optional OCR."""
    pdf_path = Path(path)
    used_ocr = False
    page_blocks: list[str] = []
    ocr_runner = ocr_fn or _default_ocr_page

    with pymupdf.open(pdf_path) as pdf_doc, pdfplumber.open(pdf_path) as plumber_doc:
        page_count = len(pdf_doc)
        for idx, pdf_page in enumerate(pdf_doc):
            text = pdf_page.get_text("text").strip()
            if len(text) < min_chars_for_digital:
                ocr_text = ocr_runner(pdf_page).strip()
                if ocr_text:
                    text = ocr_text
                    used_ocr = True

            tables_md: list[str] = []
            if idx < len(plumber_doc.pages):
                for raw_table in plumber_doc.pages[idx].extract_tables() or []:
                    md = rows_to_markdown_table(raw_table)
                    if md:
                        tables_md.append(md)

            combined = "\n\n".join(part for part in [text, *tables_md] if part)
            if combined:
                page_blocks.append(combined)

    normalized = re.sub(r"\n{3,}", "\n\n", "\n\n".join(page_blocks)).strip()
    return ParsedDocument(
        text=normalized,
        source=str(pdf_path),
        file_type="pdf",
        page_count=page_count,
        used_ocr=used_ocr,
    )


def parse_file(path: Path | str) -> ParsedDocument:
    """Dispatch parsing based on file extension (.html, .htm, .pdf, .txt, .md)."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".html", ".htm"}:
        return parse_html(file_path.read_text(encoding="utf-8", errors="ignore"), str(file_path))
    if suffix == ".pdf":
        return parse_pdf(file_path)
    if suffix in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        return ParsedDocument(
            text=text,
            source=str(file_path),
            file_type=suffix.lstrip("."),
            page_count=1,
        )
    raise ValueError(f"Unsupported file format: {suffix}")
