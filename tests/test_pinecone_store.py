"""Unit tests for PineconeVectorStore with mocked Pinecone client and embedder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import Settings
from src.indexing.pinecone_store import PineconeVectorStore, build_chunk_id
from src.ingestion.chunker import DocumentChunk
from src.ingestion.pipeline import ingest_local_file


class FakeEmbedder:
    """Deterministic lightweight embedder for offline unit tests."""

    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t)), 0.1, 0.2, 0.3] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 0.1, 0.2, 0.3]


@dataclass
class _FakeIndexInfo:
    name: str


class FakeIndex:
    """In-memory Pinecone index stub."""

    def __init__(self) -> None:
        self.upserted: list[dict[str, Any]] = []
        self.last_query_kwargs: dict[str, Any] = {}

    def upsert(self, vectors: list[dict[str, Any]], namespace: str = "") -> None:
        self.upserted.extend(vectors)

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.last_query_kwargs = kwargs
        return {
            "matches": [
                {
                    "id": self.upserted[0]["id"],
                    "score": 0.94,
                    "metadata": self.upserted[0]["metadata"],
                }
            ]
        }


class FakePineconeClient:
    """Stub Pinecone client tracking index creation and queries."""

    def __init__(self, existing_indexes: list[str] | None = None) -> None:
        self.indexes = set(existing_indexes or [])
        self.created_specs: list[dict[str, Any]] = []
        self.index_stub = FakeIndex()

    def list_indexes(self) -> list[_FakeIndexInfo]:
        return [_FakeIndexInfo(name=n) for n in self.indexes]

    def create_index(self, **kwargs: Any) -> None:
        self.indexes.add(kwargs["name"])
        self.created_specs.append(kwargs)

    def Index(self, name: str) -> FakeIndex:
        return self.index_stub


def test_upsert_creates_index_and_stores_metadata() -> None:
    """upsert_chunks should auto-create a 4-dim cosine index and store text + metadata."""
    settings = Settings(_env_file=None, pinecone_api_key="pc-test", pinecone_index_name="fin-idx")
    client = FakePineconeClient()
    store = PineconeVectorStore(settings=settings, client=client, embedder=FakeEmbedder())

    chunk = DocumentChunk(
        text="Azure and cloud services grew 24%.",
        company_ticker="MSFT",
        year=2025,
        document_type="10-K",
        section="MD&A",
        source="msft_2025.htm",
        chunk_index=0,
        metadata={
            "company_ticker": "MSFT",
            "year": 2025,
            "document_type": "10-K",
            "section": "MD&A",
            "source": "msft_2025.htm",
            "chunk_index": 0,
        },
    )

    count = store.upsert_chunks([chunk])
    assert count == 1
    assert len(client.created_specs) == 1
    assert client.created_specs[0]["dimension"] == 4
    assert client.created_specs[0]["metric"] == "cosine"
    assert client.index_stub.upserted[0]["id"] == build_chunk_id(chunk)
    assert client.index_stub.upserted[0]["metadata"]["text"] == chunk.text

    matches = store.query("cloud growth", top_k=3, filters={"company_ticker": "MSFT"})
    assert len(matches) == 1
    assert matches[0]["score"] == 0.94
    assert matches[0]["metadata"]["company_ticker"] == "MSFT"
    assert client.index_stub.last_query_kwargs["filter"] == {"company_ticker": "MSFT"}


def test_ingest_local_file_end_to_end(tmp_path: Path) -> None:
    """ingest_local_file should parse HTML, chunk tables, and upsert to Pinecone."""
    html_file = tmp_path / "aapl_2025.htm"
    html_file.write_text(
        "<html><body><h1>Item 7. Management's Discussion and Analysis</h1>"
        "<p>Services revenue reached an all-time high.</p>"
        "<table><tr><th>Category</th><th>FY25</th></tr>"
        "<tr><td>Services</td><td>$96B</td></tr></table></body></html>",
        encoding="utf-8",
    )
    settings = Settings(_env_file=None, pinecone_api_key="pc-test", pinecone_index_name="fin-idx")
    client = FakePineconeClient(existing_indexes=["fin-idx"])
    store = PineconeVectorStore(settings=settings, client=client, embedder=FakeEmbedder())

    result = ingest_local_file(
        file_path=html_file,
        company_ticker="AAPL",
        year=2025,
        document_type="10-K",
        store=store,
        settings=settings,
    )
    assert result.ticker == "AAPL"
    assert result.chunk_count >= 2
    assert result.upserted_count == result.chunk_count
    assert len(client.index_stub.upserted) == result.chunk_count

