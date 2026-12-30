"""Unit tests for the table-preserving financial document chunker."""

from __future__ import annotations

from src.ingestion.chunker import chunk_document, detect_section


def test_detect_section_identifies_financial_headings() -> None:
    """Section detector should map standard 10-K headings to normalized labels."""
    assert detect_section("Item 1A. Risk Factors\nSupply chain delays...") == "Risk Factors"
    assert detect_section("Item 7. Management's Discussion and Analysis") == "MD&A"
    assert detect_section("Consolidated Statements of Operations") == "Income Statement"
    assert detect_section("Consolidated Balance Sheets") == "Balance Sheet"


def test_chunk_document_preserves_tables_and_metadata() -> None:
    """Tables must stay intact and carry accurate section/ticker/year metadata."""
    text = (
        "Item 7. Management's Discussion and Analysis\n\n"
        "Revenue grew strongly across cloud services. Operating margins improved.\n\n"
        "| Metric | FY2024 | FY2025 |\n"
        "| --- | --- | --- |\n"
        "| Revenue | $245.1B | $278.4B |\n"
        "| Operating Income | $109.4B | $125.0B |\n\n"
        "Item 1A. Risk Factors\n\n"
        "Cybersecurity threats and regulatory changes could impact future results."
    )
    chunks = chunk_document(
        text=text,
        company_ticker="msft",
        year=2025,
        document_type="10-k",
        source="data/raw/MSFT/2025_10-K.htm",
        chunk_size=180,
        chunk_overlap=30,
    )
    assert len(chunks) >= 3

    table_chunks = [c for c in chunks if "| Metric | FY2024 | FY2025 |" in c.text]
    assert len(table_chunks) == 1
    assert "| Operating Income | $109.4B | $125.0B |" in table_chunks[0].text
    assert table_chunks[0].section == "MD&A"
    assert table_chunks[0].metadata["company_ticker"] == "MSFT"
    assert table_chunks[0].metadata["year"] == 2025
    assert table_chunks[0].metadata["document_type"] == "10-K"

    risk_chunks = [c for c in chunks if "Cybersecurity threats" in c.text]
    assert len(risk_chunks) == 1
    assert risk_chunks[0].section == "Risk Factors"


def test_oversized_table_splits_only_between_rows_with_header() -> None:
    """Oversized tables must repeat Markdown headers and never split mid-row."""
    rows = "\n".join(f"| Row {i} | ${i * 100}M |" for i in range(1, 15))
    table = "| Line Item | Amount |\n| --- | --- |\n" + rows

    chunks = chunk_document(
        text=table,
        company_ticker="AAPL",
        year=2024,
        document_type="10-K",
        source="aapl.htm",
        max_table_chars=160,
    )
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.startswith("| Line Item | Amount |\n| --- | --- |")


def test_chunk_document_skips_exhibit_index_boilerplate() -> None:
    """Exhibit reference rows should be dropped while financial content is kept."""
    text = (
        "Item 7. Management's Discussion and Analysis\n\n"
        "Estimated interest payments totaled $18,113 million.\n\n"
        "Exhibit 10.33 Letter dated April 27, 2017 — incorporated herein by reference "
        "to Exhibit 10.33 of the Company's Form 10-Q."
    )
    chunks = chunk_document(
        text=text,
        company_ticker="KO",
        year=2025,
        document_type="10-K",
        source="ko_2025.htm",
    )
    assert any("18,113" in c.text for c in chunks)
    assert not any("incorporated herein by reference" in c.text.lower() for c in chunks)
