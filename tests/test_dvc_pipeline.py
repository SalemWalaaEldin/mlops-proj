"""Offline DVC stage checks; external services are replaced with test doubles."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from src.ingestion import dvc_pipeline as pipeline
from src.ingestion.edgar_client import FilingMetadata


@pytest.fixture
def edgar(monkeypatch):
    filing = FilingMetadata(
        ticker="MSFT", cik="0000789019", form_type="10-K", filing_date="2025-07-30",
        year=2025, accession_number="example", primary_document="report.html",
        url="https://example.org/report.html",
    )
    edgar = Mock()
    edgar.list_filings.return_value = [filing, replace(filing, year=2024)]

    def download(record, output_dir, overwrite):
        assert overwrite is True
        path = output_dir / f"{record.year}.html"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("<p>Financial report</p>", encoding="utf-8")
        return path

    edgar.download_filing.side_effect = download
    client = Mock()
    client.return_value.__enter__ = Mock(return_value=edgar)
    client.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(pipeline, "EdgarClient", client)
    monkeypatch.setattr(
        pipeline, "get_settings", lambda: SimpleNamespace(sec_user_agent="Test test@school.edu")
    )
    return edgar


def test_fetch_selects_fiscal_years(tmp_path, edgar):
    pipeline.fetch_filings({"ticker": "msft", "form_type": "10-K", "years": [2024, 2025]},
                           tmp_path)
    manifest = pipeline.read_json(tmp_path / "manifest.json")
    assert [record["year"] for record in manifest] == [2024, 2025]
    assert all((tmp_path / record["path"]).exists() for record in manifest)
    edgar.list_filings.assert_called_once_with(ticker="MSFT", form_types=("10-K",), limit=100)


def test_fetch_missing_year_fails_before_downloading(tmp_path, edgar):
    with pytest.raises(ValueError, match="2023"):
        pipeline.fetch_filings({"ticker": "MSFT", "form_type": "10-K", "years": [2023]},
                               tmp_path)
    edgar.download_filing.assert_not_called()
    assert not (tmp_path / "manifest.json").exists()


def test_fetch_rejects_placeholder_contact(tmp_path, edgar, monkeypatch):
    monkeypatch.setattr(pipeline, "get_settings", lambda: SimpleNamespace(
        sec_user_agent="FinAgentMLOps contact@example.com"))
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        pipeline.fetch_filings({"ticker": "MSFT", "form_type": "10-K", "years": [2025]},
                               tmp_path)
    pipeline.EdgarClient.assert_not_called()


@pytest.fixture
def chunks(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "report.html").write_text(
        "<h1>Item 7. Management's Discussion and Analysis</h1>"
        "<p>Revenue increased during the fiscal year. Operating costs fell.</p>"
        "<table><tr><th>Year</th><th>Revenue</th></tr>"
        "<tr><td>2025</td><td>100</td></tr></table>", encoding="utf-8",
    )
    url = "https://example.org/report.html"
    pipeline.write_json(raw / "manifest.json", [
        {"ticker": "MSFT", "year": 2025, "form_type": "10-K", "url": url,
         "path": "report.html"},
    ])
    output = tmp_path / "chunks.json"
    params = {"chunk_size": 1200, "chunk_overlap": 150, "max_table_chars": 2000}
    count = pipeline.prepare_chunks(params, raw, output)
    records = pipeline.read_json(output)
    assert count >= 2
    assert all(record["source"] == record["metadata"]["source"] == url for record in records)
    assert any("|" in record["text"] for record in records)
    original = output.read_bytes()
    pipeline.prepare_chunks(params, raw, output)
    assert output.read_bytes() == original
    return output


def test_chunk_and_index_isolate_snapshots(tmp_path, chunks):
    store = Mock(index_name="test-index")
    store.upsert_chunks.side_effect = lambda rows, **kwargs: len(rows)
    settings = {"embedding_model": "test-model", "batch_size": 64}
    output = tmp_path / "index.json"
    first = pipeline.index_chunks(settings, chunks, output, store)
    second = pipeline.index_chunks(settings, chunks, output, store)
    assert first == second == pipeline.read_json(output)
    assert first["upserted_count"] == len(pipeline.read_json(chunks))
    assert first["namespace"].startswith("dvc-")
    assert all(call.kwargs["namespace"] == first["namespace"]
               for call in store.upsert_chunks.call_args_list)
    changed = pipeline.index_chunks({**settings, "embedding_model": "other"},
                                    chunks, output, store)
    assert changed["namespace"] != first["namespace"]
    records = pipeline.read_json(chunks)
    records[0]["text"] += " Updated revenue."
    pipeline.write_json(chunks, records)
    changed_data = pipeline.index_chunks(settings, chunks, output, store)
    assert changed_data["namespace"] != first["namespace"]


def test_index_uses_existing_store_and_deterministic_ids(tmp_path, chunks):
    from src.config import Settings
    from src.indexing.pinecone_store import PineconeVectorStore
    from tests.test_pinecone_store import FakeEmbedder, FakePineconeClient

    client = FakePineconeClient(existing_indexes=["test-index"])
    store = PineconeVectorStore(
        settings=Settings(_env_file=None, pinecone_index_name="test-index"),
        client=client, embedder=FakeEmbedder(),
    )
    namespaces = []
    original_upsert = client.index_stub.upsert

    def upsert(vectors, namespace=""):
        namespaces.append(namespace)
        original_upsert(vectors, namespace)

    client.index_stub.upsert = upsert
    settings = {"embedding_model": "fake", "batch_size": 1}
    output = tmp_path / "index.json"
    first = pipeline.index_chunks(settings, chunks, output, store)
    ids = [record["id"] for record in client.index_stub.upserted]
    pipeline.index_chunks(settings, chunks, output, store)
    assert [record["id"] for record in client.index_stub.upserted[len(ids):]] == ids
    assert set(namespaces) == {first["namespace"]}
    assert not client.created_specs


def test_partial_index_does_not_write_success_manifest(tmp_path, chunks):
    store = Mock(index_name="test-index")
    store.upsert_chunks.return_value = 0
    output = tmp_path / "index.json"
    with pytest.raises(RuntimeError, match="Expected"):
        pipeline.index_chunks({"embedding_model": "fake", "batch_size": 64},
                              chunks, output, store)
    assert not output.exists()


@pytest.mark.parametrize("size,overlap,table", [(100, 100, 2000), (0, 0, 100),
                                             (100, -1, 100), (100, 10, 0)])
def test_invalid_chunk_parameters(tmp_path, size, overlap, table):
    with pytest.raises(ValueError, match="chunk_overlap"):
        pipeline.prepare_chunks({"chunk_size": size, "chunk_overlap": overlap,
                                 "max_table_chars": table}, tmp_path)


def test_empty_chunks_rejected_before_remote_write(tmp_path):
    source = tmp_path / "chunks.json"
    pipeline.write_json(source, [])
    store = Mock()
    with pytest.raises(ValueError, match="empty"):
        pipeline.index_chunks({"embedding_model": "fake", "batch_size": 64},
                              source, tmp_path / "index.json", store)
    store.upsert_chunks.assert_not_called()


def test_pipeline_configuration_tracks_inputs_and_isolates_outputs():
    config = yaml.safe_load(pipeline.Path("dvc.yaml").read_text(encoding="utf-8"))
    stages = config["stages"]
    assert list(stages) == ["fetch", "chunk", "index"]
    assert str(pipeline.RAW).replace("\\", "/") in stages["chunk"]["deps"]
    assert str(pipeline.CHUNKS).replace("\\", "/") in stages["index"]["deps"]
    assert stages["index"]["always_changed"] is True
    assert stages["index"]["outs"][0][pipeline.INDEX_MANIFEST.as_posix()]["cache"] is False
