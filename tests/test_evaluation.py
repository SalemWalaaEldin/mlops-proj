"""Offline evaluation checks; no LLM calls or fabricated evaluation reports."""

import asyncio
import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eval import run_eval as evaluation


def test_golden_dataset_has_sourced_unique_examples():
    rows = evaluation.load_golden(Path("eval/golden_dataset.json"))
    assert len(rows) == 6
    assert any("Compare" in row["question"] for row in rows)


@pytest.mark.parametrize("data", [[], [{"id": "a"}], [
    {"id": "a", "question": "Question", "reference": "Answer", "sources": []},
]])
def test_invalid_golden_dataset_rejected(tmp_path, data):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        evaluation.load_golden(path)


@pytest.fixture
def snapshot(tmp_path):
    payload = b'[{"text": "Revenue"}]'
    chunks = tmp_path / "chunks.json"
    chunks.write_bytes(payload)
    model = "test-model"
    manifest = {
        "namespace": "dvc-" + hashlib.sha256(model.encode() + b"\0" + payload).hexdigest()[:32],
        "index_name": "test-index", "embedding_model": model,
        "chunks_sha256": hashlib.sha256(payload).hexdigest(),
        "chunk_count": 1, "upserted_count": 1,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, chunks, manifest


def test_snapshot_must_match_current_chunks(snapshot):
    path, chunks, manifest = snapshot
    assert evaluation.load_snapshot(path, chunks) == manifest
    chunks.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        evaluation.load_snapshot(path, chunks)


def test_snapshot_rejects_default_namespace(snapshot):
    path, chunks, manifest = snapshot
    manifest["namespace"] = ""
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="namespace"):
        evaluation.load_snapshot(path, chunks)


def test_adapter_queries_only_recorded_namespace():
    store = Mock()
    adapter = evaluation.SnapshotStore(store, "dvc-snapshot")
    adapter.query("revenue", top_k=3, filters={"year": 2025})
    store.query.assert_called_once_with(query_text="revenue", top_k=3,
                                       filters={"year": 2025}, namespace="dvc-snapshot")
    assert not hasattr(adapter, "upsert_chunks")


def test_evaluation_agent_disables_implicit_ingestion(monkeypatch, snapshot):
    import src.agent.graph as graph
    import src.indexing.pinecone_store as pinecone

    builder = Mock()
    monkeypatch.setattr(graph, "build_agent", builder)
    monkeypatch.setattr(pinecone, "PineconeVectorStore", Mock())
    evaluation.create_agent(snapshot[2])
    args = builder.call_args.kwargs
    assert args["auto_ingest"] is args["background_ingest"] is False
    assert args["settings"].langchain_tracing_v2 is False
    assert isinstance(args["store"], evaluation.SnapshotStore)


def test_collects_actual_answer_and_retrieved_contexts():
    examples = [{"id": "a", "question": "Revenue?", "reference": "100"}]
    agent = Mock()
    agent.invoke.return_value = {"answer": "Revenue was 100.",
                                 "retrieved_docs": [{"text": "Revenue: 100"}]}
    rows, latencies = evaluation.collect_responses(examples, agent)
    assert rows == [{"user_input": "Revenue?", "reference": "100",
                     "response": "Revenue was 100.", "retrieved_contexts": ["Revenue: 100"]}]
    assert latencies[0] >= 0
    agent.invoke.return_value = {"answer": "Not found", "retrieved_docs": []}
    with pytest.raises(ValueError, match="No usable"):
        evaluation.collect_responses(examples, agent)


def test_scores_reject_nan_instead_of_reporting_false_success():
    scores = dict.fromkeys(evaluation.METRICS, 0.75)
    assert evaluation.summarize_scores([scores, scores]) == scores
    with pytest.raises(ValueError, match="Non-finite"):
        evaluation.summarize_scores([{**scores, "faithfulness": float("nan")}])


def test_ragas_generates_three_questions_without_sending_groq_n_three(monkeypatch):
    pytest.importorskip("ragas")
    from langchain_core.prompt_values import StringPromptValue

    from eval.groq_client import RequestPacer

    requested = []

    def fake_create(**kwargs):
        requested.append(kwargs.get("n", 1))
        assert kwargs.get("n", 1) == 1
        return {"model": "test-model", "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant",
                             "content": '{"question": "Revenue?", "noncommittal": 0}'}}]}

    monkeypatch.setattr(evaluation, "get_settings", lambda: SimpleNamespace(groq_api_key="test"))
    wrapper = evaluation.create_judge("test-model", RequestPacer(interval_seconds=0))
    wrapper.langchain_llm.client = SimpleNamespace(create=fake_create)
    result = asyncio.run(wrapper.agenerate_text(StringPromptValue(text="Generate a question"), n=3))
    assert requested == [1, 1, 1]
    assert len(result.generations[0]) == 3


def test_tracking_logs_scores_provenance_and_failure(tmp_path, monkeypatch, snapshot):
    path, chunks, _ = snapshot
    mlflow = Mock()
    mlflow.start_run.return_value.__enter__ = Mock(
        return_value=SimpleNamespace(info=SimpleNamespace(run_id="test-run")))
    mlflow.start_run.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setattr(evaluation, "version", lambda name: "test-version")
    monkeypatch.setattr(evaluation, "get_settings", lambda: SimpleNamespace(
        groq_api_key="test-secret", pinecone_api_key="test-secret",
        groq_model="test-model", mlflow_tracking_uri="http://localhost:5000"))
    monkeypatch.setattr(evaluation, "create_agent", lambda manifest, pacer: Mock())
    monkeypatch.setattr(evaluation, "collect_responses", lambda examples, agent: ([{
        "user_input": "Q", "response": "A", "reference": "A", "retrieved_contexts": ["A"]
    }], [0.2]))
    scores = dict.fromkeys(evaluation.METRICS, 0.75)
    monkeypatch.setattr(evaluation, "score_samples", lambda *args: [scores])
    args = Namespace(dataset=Path("eval/golden_dataset.json"), limit=1, manifest=path,
                     chunks=chunks, output=tmp_path, tracking_uri=None, experiment="test",
                     run_name="test", judge_model=None, request_interval=7.0)
    report = evaluation.run(args)
    assert report["metrics"]["faithfulness"] == 0.75
    assert report["examples"][0]["id"] == "msft-revenue-2024"
    assert "test-secret" not in str(mlflow.log_params.call_args)
    assert (tmp_path / "test-run" / "predictions.json").exists()
    assert (tmp_path / "test-run" / "results.json").exists()
    mlflow.log_metrics.assert_called_once()
    scores["faithfulness"] = float("nan")
    (tmp_path / "test-run" / "score_checkpoint.json").unlink()
    with pytest.raises(ValueError, match="Non-finite"):
        evaluation.run(args)
    assert mlflow.start_run.return_value.__exit__.call_args.args[0] is ValueError


def test_saved_predictions_require_matching_questions_and_corpus(tmp_path, snapshot):
    _, chunks, _ = snapshot
    examples = [{"question": "Revenue?", "reference": "100"}]
    samples = [{"user_input": "Revenue?", "reference": "100", "response": "Revenue was 100.",
                "retrieved_contexts": ["Revenue"]}]
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(samples), encoding="utf-8")
    assert evaluation.load_predictions(path, examples, chunks) == samples
    with pytest.raises(ValueError, match="golden"):
        evaluation.load_predictions(path, [{"question": "Other?", "reference": "100"}], chunks)
    samples[0]["retrieved_contexts"] = ["A different document"]
    path.write_text(json.dumps(samples), encoding="utf-8")
    with pytest.raises(ValueError, match="corpus"):
        evaluation.load_predictions(path, examples, chunks)


def test_scoring_resumes_completed_questions_after_quota_failure(tmp_path, monkeypatch):
    from eval.groq_client import QuotaCooldownError

    samples = [{"user_input": "Question one"}, {"user_input": "Question two"}]
    checkpoint = tmp_path / "checkpoint.json"
    first_scores = dict.fromkeys(evaluation.METRICS, 0.5)
    second_scores = dict.fromkeys(evaluation.METRICS, 0.8)
    scorer = Mock(side_effect=[[first_scores], QuotaCooldownError("wait")])
    monkeypatch.setattr(evaluation, "score_samples", scorer)
    with pytest.raises(QuotaCooldownError):
        evaluation.score_with_checkpoints(samples, "judge", "embedder", None, checkpoint)
    assert json.loads(checkpoint.read_text())["rows"] == [first_scores]
    scorer = Mock(return_value=[second_scores])
    monkeypatch.setattr(evaluation, "score_samples", scorer)
    rows = evaluation.score_with_checkpoints(samples, "judge", "embedder", None, checkpoint)
    assert rows == [first_scores, second_scores]
    scorer.assert_called_once_with([samples[1]], "judge", "embedder", None)
    with pytest.raises(ValueError, match="changed"):
        evaluation.score_with_checkpoints(samples, "other-judge", "embedder", None, checkpoint)
