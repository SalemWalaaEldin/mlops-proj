from src.config import get_settings
from src.indexing.pinecone_store import PineconeVectorStore

store = PineconeVectorStore(settings=get_settings())

# Change this to a year printed by manual_ingest_msft.py
year = 2025

results = store.query(
    query_text="Microsoft revenue and financial performance",
    top_k=5,
    filters={
        "company_ticker": "MSFT",
        "year": year,
        "document_type": "10-K",
    },
)

print("Retrieved documents:", len(results))

for document in results:
    print("\n--------------------")
    print("ID:", document["id"])
    print("Score:", document["score"])
    print("Metadata:", document["metadata"])
    print("Text preview:", document["text"][:300])