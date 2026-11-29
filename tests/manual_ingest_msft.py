
"""Download and index Microsoft's recent SEC 10-K filings."""

from src.config import get_settings
from src.indexing.pinecone_store import PineconeVectorStore
from src.ingestion.pipeline import ingest_from_edgar

settings = get_settings()

store = PineconeVectorStore(settings=settings)

print("Starting Microsoft SEC filing ingestion...")

results = ingest_from_edgar(
    ticker="MSFT",
    form_types=("10-K",),
    limit=3,
    store=store,
    settings=settings,
)

if not results:
    raise RuntimeError("No Microsoft 10-K filings were found.")

print("\nINGESTION RESULTS")

for result in results:
    print("\n-----------------------------")
    print("Ticker:", result.ticker)
    print("Year:", result.year)
    print("Document type:", result.document_type)
    print("Source:", result.source_path)
    print("Chunks:", result.chunk_count)
    print("Upserted:", result.upserted_count)

print("\nMicrosoft ingestion completed!")