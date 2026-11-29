"""HuggingFace embedder and Pinecone Serverless vector store integration."""

from __future__ import annotations

import hashlib
from typing import Any, Protocol

from pinecone import Pinecone, ServerlessSpec

from src.config import Settings, get_settings
from src.ingestion.chunker import DocumentChunk


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HuggingFaceEmbedder:
    """Lazy-loading open-source HuggingFace SentenceTransformer embedder."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: Any = None
        self._dimension: int | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            dim_fn = getattr(
                self._model,
                "get_embedding_dimension",
                self._model.get_sentence_embedding_dimension,
            )
            self._dimension = int(dim_fn())
        return self._model

    @property
    def dimension(self) -> int:
        """Return vector dimensionality for the configured model."""
        if self._dimension is None:
            self._get_model()
        assert self._dimension is not None
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized dense vectors for a batch of document texts."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized dense vector for a search query."""
        # BGE models benefit from the standard retrieval prefix on short queries.
        query_text = (
            f"Represent this sentence for searching relevant passages: {text}"
            if "bge-" in self.model_name.lower()
            else text
        )
        return self.embed_documents([query_text])[0]


def build_chunk_id(chunk: DocumentChunk) -> str:
    """Generate a deterministic, idempotent Pinecone vector ID for a chunk."""
    source_hash = hashlib.sha256(chunk.source.encode("utf-8")).hexdigest()[:10]
    return (
        f"{chunk.company_ticker}_{chunk.year}_{chunk.document_type}"
        f"_{source_hash}_{chunk.chunk_index}"
    )


class PineconeVectorStore:
    """Manages Pinecone Serverless index lifecycle, upserts, and metadata-filtered search."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if client is not None:
            self._client = client
        else:
            if not self.settings.pinecone_api_key:
                raise ValueError("PINECONE_API_KEY is not configured in settings or .env.")
            self._client = Pinecone(api_key=self.settings.pinecone_api_key)

        self.embedder: Embedder = embedder or HuggingFaceEmbedder(self.settings.embedding_model)
        self.index_name = self.settings.pinecone_index_name

    def ensure_index(self) -> None:
        """Create the Pinecone Serverless index if it does not already exist."""
        existing = {
            idx["name"] if isinstance(idx, dict) else idx.name
            for idx in self._client.list_indexes()
        }
        if self.index_name in existing:
            return

        self._client.create_index(
            name=self.index_name,
            dimension=self.embedder.dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=self.settings.pinecone_cloud,
                region=self.settings.pinecone_region,
            ),
        )

    def _get_index(self) -> Any:
        return self._client.Index(self.index_name)

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        batch_size: int = 64,
        namespace: str = "",
    ) -> int:
        """Embed and upsert document chunks into Pinecone in batches."""
        if not chunks:
            return 0

        self.ensure_index()
        index = self._get_index()
        total_upserted = 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = self.embedder.embed_documents([c.text for c in batch])
            payload = [
                {
                    "id": build_chunk_id(chunk),
                    "values": vec,
                    "metadata": {
                        **chunk.metadata,
                        "text": chunk.text,
                    },
                }
                for chunk, vec in zip(batch, vectors, strict=True)
            ]
            index.upsert(vectors=payload, namespace=namespace)
            total_upserted += len(payload)

        return total_upserted

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        namespace: str = "",
    ) -> list[dict[str, Any]]:
        """Query Pinecone with optional metadata filtering (ticker, year, document_type)."""
        query_vec = self.embedder.embed_query(query_text)
        index = self._get_index()

        kwargs: dict[str, Any] = {
            "vector": query_vec,
            "top_k": top_k,
            "include_metadata": True,
            "namespace": namespace,
        }
        if filters:
            kwargs["filter"] = filters

        response = index.query(**kwargs)
        raw_matches = (
            response.get("matches", []) if isinstance(response, dict) else response.matches
        )

        results: list[dict[str, Any]] = []
        for match in raw_matches:
            if isinstance(match, dict):
                mid = match.get("id", "")
                score = float(match.get("score", 0.0))
                meta = dict(match.get("metadata") or {})
            else:
                mid = match.id
                score = float(match.score)
                meta = dict(match.metadata or {})

            text = str(meta.pop("text", ""))
            results.append(
                {
                    "id": mid,
                    "score": score,
                    "text": text,
                    "metadata": meta,
                }
            )
        return results
