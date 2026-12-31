"""Reproducible SEC filing, chunking and indexing stages for DVC."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from src.config import get_settings
from src.ingestion.chunker import DocumentChunk, chunk_document
from src.ingestion.edgar_client import EdgarClient
from src.ingestion.parser import parse_file

if TYPE_CHECKING:
    from src.indexing.pinecone_store import PineconeVectorStore

RAW = Path("data/raw/dvc_filings")
CHUNKS = Path("data/processed/dvc_chunks.json")
INDEX_MANIFEST = Path("data/processed/dvc_index_manifest.json")


def write_json(path: Path, data: Any) -> None:
    """Write stable UTF-8 JSON with identical bytes across operating systems."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.write_bytes(payload.encode("utf-8"))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_filings(params: dict, output: Path = RAW) -> None:
    """Download selected fiscal years using the existing rate-limited EDGAR client."""
    ticker = str(params["ticker"]).strip().upper()
    form = str(params["form_type"]).strip().upper()
    years = {int(year) for year in params["years"]}
    if not ticker or not years or form != "10-K":
        raise ValueError("Specify a ticker, one or more fiscal years and form_type 10-K.")
    settings = get_settings()
    if "example.com" in settings.sec_user_agent.lower():
        raise ValueError("Configure SEC_USER_AGENT with your real contact email in .env.")

    with EdgarClient(user_agent=settings.sec_user_agent) as edgar:
        filings = edgar.list_filings(ticker=ticker, form_types=(form,), limit=100)
        selected = {}
        for filing in filings:
            if filing.year in years:
                selected.setdefault(filing.year, filing)
        missing = years - selected.keys()
        if missing:
            raise ValueError(f"SEC filings not found for {ticker}: {sorted(missing)}")
        records = []
        for year in sorted(years):
            filing = selected[year]
            path = edgar.download_filing(filing, output_dir=output, overwrite=True)
            records.append({**asdict(filing), "path": path.relative_to(output).as_posix()})
    write_json(output / "manifest.json", records)


def prepare_chunks(params: dict, raw: Path = RAW, output: Path = CHUNKS) -> int:
    """Reuse parsing and table-preserving chunking; retain stable SEC source URLs."""
    size = int(params["chunk_size"])
    overlap = int(params["chunk_overlap"])
    table_size = int(params["max_table_chars"])
    if not 0 <= overlap < size or table_size <= 0:
        raise ValueError("Require 0 <= chunk_overlap < chunk_size and max_table_chars > 0.")
    records = []
    for filing in read_json(raw / "manifest.json"):
        parsed = parse_file(raw / filing["path"])
        chunks = chunk_document(
            text=parsed.text,
            company_ticker=filing["ticker"],
            year=filing["year"],
            document_type=filing["form_type"],
            source=filing["url"],
            chunk_size=size,
            chunk_overlap=overlap,
            max_table_chars=table_size,
        )
        if not chunks:
            raise ValueError(f"No chunks created for {filing['url']}")
        records.extend(asdict(chunk) for chunk in chunks)
    if not records:
        raise ValueError("No chunks created; check the filing manifest.")
    write_json(output, records)
    return len(records)


def index_chunks(
    params: dict,
    source: Path = CHUNKS,
    output: Path = INDEX_MANIFEST,
    store: PineconeVectorStore | None = None,
) -> dict:
    """Upsert into an isolated namespace identified by chunk contents and model."""
    model = str(params["embedding_model"]).strip()
    batch_size = int(params["batch_size"])
    if not model or batch_size <= 0:
        raise ValueError("Specify an embedding model and a positive batch size.")
    payload = source.read_bytes()
    chunks = [DocumentChunk(**record) for record in json.loads(payload)]
    if not chunks:
        raise ValueError("Cannot index an empty chunk dataset.")
    digest = hashlib.sha256(model.encode("utf-8") + b"\0" + payload).hexdigest()
    namespace = f"dvc-{digest[:32]}"
    if store is None:
        from src.indexing.pinecone_store import PineconeVectorStore

        settings = get_settings().model_copy(update={"embedding_model": model})
        store = PineconeVectorStore(settings=settings)
    count = store.upsert_chunks(chunks, batch_size=batch_size, namespace=namespace)
    if count != len(chunks):
        raise RuntimeError(f"Expected {len(chunks)} upserts; received {count}.")
    manifest = {
        "embedding_model": model,
        "index_name": store.index_name,
        "namespace": namespace,
        "chunks_sha256": hashlib.sha256(payload).hexdigest(),
        "chunk_count": len(chunks),
        "upserted_count": count,
    }
    write_json(output, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "chunk", "index"))
    args = parser.parse_args()
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    if args.stage == "fetch":
        fetch_filings(params["ingestion"])
        print(f"Filings saved in {RAW}")
    elif args.stage == "chunk":
        count = prepare_chunks(params["chunking"])
        print(f"Saved {count} chunks to {CHUNKS}")
    else:
        print(json.dumps(index_chunks(params["indexing"]), indent=2))


if __name__ == "__main__":
    main()
