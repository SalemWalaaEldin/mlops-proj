"""Unit tests for HTML and PDF financial document parsers."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from src.ingestion.parser import parse_file, parse_html, parse_pdf


def test_parse_html_preserves_tables_and_strips_scripts() -> None:
    """HTML parser should strip scripts/hidden XBRL and convert tables to Markdown."""
    html = """
    <html>
      <head><script>console.log('ignore me');</script></head>
      <body>
        <div style="display:none">Hidden XBRL text</div>
        <h1>Item 7. Management's Discussion and Analysis</h1>
        <p>Cloud revenue increased by 22% year over year.</p>
        <table>
          <tr><th>Segment</th><th>2024</th><th>2025</th></tr>
          <tr><td>Intelligent Cloud</td><td>$96B</td><td>$112B</td></tr>
        </table>
      </body>
    </html>
    """
    parsed = parse_html(html, source="msft_10k.htm")
    assert "ignore me" not in parsed.text
    assert "Hidden XBRL text" not in parsed.text
    assert "Cloud revenue increased by 22% year over year." in parsed.text
    assert "| Segment | 2024 | 2025 |" in parsed.text
    assert "| Intelligent Cloud | $96B | $112B |" in parsed.text


def test_parse_html_collapses_empty_spacer_columns() -> None:
    """SEC HTML tables with empty colspan spacer cells should collapse empty columns."""
    html = """
    <table>
      <tr><td></td><th>Metric</th><td></td><th>Total</th><td></td></tr>
      <tr><td></td><td>Estimated interest payments</td><td></td><td>18,113</td><td></td></tr>
    </table>
    """
    parsed = parse_html(html, source="ko.htm")
    assert "| Metric | Total |" in parsed.text
    assert "| Estimated interest payments | 18,113 |" in parsed.text
    assert "|  |" not in parsed.text


def test_parse_pdf_digital_and_ocr_fallback(tmp_path: Path) -> None:
    """PDF parser should extract text and trigger OCR fallback on blank/scanned pages."""
    digital_pdf = tmp_path / "digital.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Consolidated Balance Sheets: Total assets were $512 billion.")
    doc.save(digital_pdf)
    doc.close()

    parsed = parse_file(digital_pdf)
    assert parsed.file_type == "pdf"
    assert parsed.used_ocr is False
    assert "Total assets were $512 billion." in parsed.text

    scanned_pdf = tmp_path / "scanned.pdf"
    blank_doc = pymupdf.open()
    blank_doc.new_page()
    blank_doc.save(scanned_pdf)
    blank_doc.close()

    ocr_parsed = parse_pdf(scanned_pdf, ocr_fn=lambda _page: "OCR extracted net income: $88B")
    assert ocr_parsed.used_ocr is True
    assert "OCR extracted net income: $88B" in ocr_parsed.text
