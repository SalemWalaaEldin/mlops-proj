"""Evaluate the existing agent on a DVC snapshot and record genuine RAGAS scores.

Run from the repository root: python -m eval.run_eval --help
Optional evaluation packages are imported only for a real evaluation run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from src.config import get_settings

METRICS = ("faithfulness", "context_precision", "context_recall", "answer_relevancy")


def load_golden(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Golden dataset must be a non-empty list.")
    seen = set()
    for row in rows:
        for key in ("id", "question", "reference"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Each example needs a non-empty {key}.")
        if row["id"] in seen:
            raise ValueError("Golden example IDs must be unique.")
        seen.add(row["id"])
        sources = row.get("sources")
        if not isinstance(sources, list) or not sources or not all(
            isinstance(source, str) and source.startswith("https://www.sec.gov/")
            for source in sources
        ):
            raise ValueError("Each example needs SEC source URLs.")
    return rows


def load_snapshot(manifest_path: Path, chunks_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(chunks_path.read_bytes()).hexdigest()
    if manifest["chunks_sha256"] != digest:
        raise ValueError("Chunks differ from the indexed snapshot; rerun DVC indexing.")
    model = manifest["embedding_model"]
    expected = hashlib.sha256(model.encode() + b"\0" + chunks_path.read_bytes()).hexdigest()
    if manifest["namespace"] != f"dvc-{expected[:32]}":
        raise ValueError("Index manifest namespace does not match the snapshot.")
    if not manifest.get("index_name"):
        raise ValueError("Index manifest needs an index name.")
    if manifest["chunk_count"] <= 0 or manifest["upserted_count"] != manifest["chunk_count"]:
        raise ValueError("Index manifest does not describe a complete upsert.")
    return manifest


class SnapshotStore:
    """Read-only query adapter: always select the recorded DVC namespace."""

    def __init__(self, store: Any, namespace: str):
        self.store = store
        self.namespace = namespace

    def query(self, query_text: str, top_k: int = 5, filters: dict | None = None) -> list:
        return self.store.query(query_text=query_text, top_k=top_k, filters=filters,
                                namespace=self.namespace)


def create_agent(manifest: dict, pacer=None):
    from src.agent.graph import build_agent
    from src.indexing.pinecone_store import PineconeVectorStore

    cfg = get_settings().model_copy(update={
        "embedding_model": manifest["embedding_model"],
        "pinecone_index_name": manifest["index_name"],
        # Evaluation artifacts go to MLflow; no external tracing by default.
        "langchain_tracing_v2": False,
    })
    store = SnapshotStore(PineconeVectorStore(settings=cfg), manifest["namespace"])
    options = {}
    if pacer is not None:
        from eval.groq_client import create_groq_client
        from src.agent.prompts import QueryPlan

        llm = create_groq_client(cfg.groq_model, cfg.groq_api_key, pacer)
        options = {"planner": llm.with_structured_output(QueryPlan), "answer_llm": llm}
    # A query-only adapter avoids implicit SEC/XBRL reads and cloud ingestion.
    return build_agent(settings=cfg, store=store, auto_ingest=False, background_ingest=False,
                       **options)


def collect_responses(examples: list[dict], agent: Any) -> tuple[list[dict], list[float]]:
    samples, latencies = [], []
    for example in examples:
        start = time.perf_counter()
        result = agent.invoke({"query": example["question"]})
        latencies.append(time.perf_counter() - start)
        contexts = [doc["text"] for doc in result.get("retrieved_docs", []) if doc.get("text")]
        if not contexts or not str(result.get("answer", "")).strip():
            raise ValueError(f"No usable answer/context for {example['id']}; check indexing.")
        samples.append({
            "user_input": example["question"], "reference": example["reference"],
            "response": result["answer"], "retrieved_contexts": contexts,
        })
    return samples, latencies


def create_judge(judge_model: str, pacer=None):
    """Let RAGAS fan out requests; Groq permits only one completion per request."""
    from ragas.llms import LangchainLLMWrapper

    from eval.groq_client import RequestPacer, create_groq_client

    judge = create_groq_client(judge_model, get_settings().groq_api_key, pacer or RequestPacer())
    return LangchainLLMWrapper(judge, bypass_n=True)


def score_samples(samples: list[dict], judge_model: str, embedding_model: str,
                  pacer=None) -> list[dict]:
    from langchain_core.embeddings import Embeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
    from ragas.run_config import RunConfig

    from src.indexing.pinecone_store import HuggingFaceEmbedder

    class LocalEmbeddings(Embeddings):
        """Adapt the project's existing CPU embedder to RAGAS/LangChain."""

        def __init__(self):
            self.embedder = HuggingFaceEmbedder(embedding_model)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return self.embedder.embed_documents(texts)

        def embed_query(self, text: str) -> list[float]:
            return self.embedder.embed_query(text)

    result = evaluate(
        dataset=EvaluationDataset.from_list(samples),
        metrics=[Faithfulness(), ContextPrecision(), ContextRecall(), AnswerRelevancy()],
        llm=create_judge(judge_model, pacer),
        embeddings=LangchainEmbeddingsWrapper(LocalEmbeddings()),
        # The paced client already handles short rate-limit retries. Long quota
        # cooldowns must propagate immediately rather than restarting the wait.
        run_config=RunConfig(max_workers=1, timeout=600, max_retries=1),
        raise_exceptions=True,
    )
    return result.to_pandas().to_dict(orient="records")


def summarize_scores(rows: list[dict]) -> dict[str, float]:
    if not rows:
        raise ValueError("No scores returned.")
    means = {}
    for metric in METRICS:
        values = [float(row[metric]) for row in rows]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite {metric}; evaluation did not complete successfully.")
        means[metric] = sum(values) / len(values)
    return means


def git_revision() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def code_fingerprint() -> str:
    """Identify working code even before the user commits the implementation."""
    digest = hashlib.sha256()
    for directory in (Path("src"), Path("eval")):
        for path in sorted(directory.rglob("*.py")):
            digest.update(path.as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def load_predictions(path: Path, examples: list[dict], chunks_path: Path) -> list[dict]:
    """Reuse genuine saved answers only when questions/references/corpus match."""
    samples = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(samples, list) or len(samples) < len(examples):
        raise ValueError("Saved predictions do not cover the selected golden examples.")
    corpus = {row["text"] for row in json.loads(chunks_path.read_text(encoding="utf-8"))}
    samples = samples[:len(examples)]
    for sample, example in zip(samples, examples, strict=True):
        if sample.get("user_input") != example["question"] or (
            sample.get("reference") != example["reference"]
        ):
            raise ValueError("Saved predictions do not match the selected golden examples.")
        if not isinstance(sample.get("response"), str) or not sample["response"].strip():
            raise ValueError("Saved prediction has no answer.")
        contexts = sample.get("retrieved_contexts")
        if not isinstance(contexts, list) or not contexts or not all(
            isinstance(context, str) and context in corpus for context in contexts
        ):
            raise ValueError("Saved prediction contexts do not match the current DVC corpus.")
    return samples


def score_with_checkpoints(samples, judge_model, embedding_model, pacer, path):
    """Commit each fully scored question so later quota failures do not lose it."""
    from src.ingestion.dvc_pipeline import write_json

    identity = {
        "samples_sha256": hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest(),
        "judge_model": judge_model, "embedding_model": embedding_model,
        "scorer_sha256": code_fingerprint(),
    }
    rows = []
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["identity"] != identity:
            raise ValueError("Score checkpoint inputs/code changed; use a fresh predictions copy.")
        rows = saved["rows"]
        if len(rows) > len(samples):
            raise ValueError("Score checkpoint has too many rows.")
        if rows:
            summarize_scores(rows)
        print(f"Reusing {len(rows)} completed question scores.")
    for index in range(len(rows), len(samples)):
        result = score_samples([samples[index]], judge_model, embedding_model, pacer)
        if len(result) != 1:
            raise ValueError("RAGAS returned an unexpected number of score rows.")
        row = summarize_scores(result)
        rows.append(row)
        write_json(path, {"identity": identity, "rows": rows})
        print(f"Saved scores for question {index + 1}/{len(samples)}.")
    return rows


def run(args: argparse.Namespace) -> dict:
    import mlflow

    from eval.groq_client import RequestPacer
    from src.ingestion.dvc_pipeline import write_json

    examples = load_golden(args.dataset)
    if args.limit:
        examples = examples[:args.limit]
    manifest = load_snapshot(args.manifest, args.chunks)
    cfg = get_settings()
    cached = getattr(args, "predictions", None)
    if not cfg.groq_api_key or (not cached and not cfg.pinecone_api_key):
        raise ValueError("Configure GROQ_API_KEY and PINECONE_API_KEY locally.")
    pacer = RequestPacer(interval_seconds=args.request_interval)
    mlflow.set_tracking_uri(args.tracking_uri or cfg.mlflow_tracking_uri)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.run_name) as active:
        mlflow.log_params({
            "groq_model": cfg.groq_model, "judge_model": args.judge_model or cfg.groq_model,
            "embedding_model": manifest["embedding_model"],
            "namespace": manifest["namespace"], "index_name": manifest["index_name"],
            "chunks_sha256": manifest["chunks_sha256"],
            "golden_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "sample_count": len(examples), "git_commit": git_revision(),
            "code_sha256": code_fingerprint(),
            "ragas_version": version("ragas"), "mlflow_version": version("mlflow"),
            "retrieval_mode": "dvc_snapshot_only",
            "request_interval_seconds": args.request_interval,
            "answers_reused": bool(cached),
        })
        for path in (Path("params.yaml"), Path("dvc.lock"), args.dataset, args.manifest):
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="provenance")
        if cached:
            samples = load_predictions(cached, examples, args.chunks)
            latencies = [None] * len(samples)
            mlflow.log_param("source_predictions_sha256",
                             hashlib.sha256(cached.read_bytes()).hexdigest())
            print(f"Reusing {len(samples)} saved answers; no new agent/Pinecone calls.")
        else:
            samples, latencies = collect_responses(examples, create_agent(manifest, pacer))
        predictions = args.output / active.info.run_id / "predictions.json"
        write_json(predictions, samples)
        mlflow.log_artifact(str(predictions))
        print(f"Predictions saved: {predictions}")
        checkpoint = (cached or predictions).with_name("score_checkpoint.json")
        try:
            rows = score_with_checkpoints(samples, args.judge_model or cfg.groq_model,
                                          manifest["embedding_model"], pacer, checkpoint)
        finally:
            if checkpoint.exists():
                mlflow.log_artifact(str(checkpoint))
        if len(rows) != len(samples):
            raise ValueError("RAGAS returned an unexpected number of score rows.")
        scores = summarize_scores(rows)
        if not cached:
            scores["mean_latency_seconds"] = sum(latencies) / len(latencies)
        mlflow.log_metrics(scores)
        report = {"run_id": active.info.run_id, "metrics": scores,
                  "examples": [{"id": example["id"], "latency_seconds": latency,
                                **{key: float(row[key]) for key in METRICS}}
                               for example, latency, row in zip(examples, latencies, rows,
                                                                 strict=True)]}
        report_path = predictions.with_name("results.json")
        write_json(report_path, report)
        mlflow.log_artifact(str(report_path))
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.json"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/processed/dvc_index_manifest.json"))
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/dvc_chunks.json"))
    parser.add_argument("--output", type=Path, default=Path("eval/results"))
    parser.add_argument("--predictions", type=Path,
                        help="Reuse saved predictions and their completed question scores.")
    parser.add_argument("--tracking-uri")
    parser.add_argument("--experiment", default="finagent-ragas")
    parser.add_argument("--run-name", default="dvc-snapshot-evaluation")
    parser.add_argument("--judge-model", help="Defaults to GROQ_MODEL; uses the Groq key.")
    parser.add_argument("--limit", type=int, help="Evaluate a subset to limit API usage.")
    parser.add_argument("--request-interval", type=float, default=7.0,
                        help="Minimum gap between Groq requests in seconds (at least 7).")
    parser.add_argument("--validate-only", action="store_true",
                        help="Validate golden examples without APIs or optional packages.")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if not math.isfinite(args.request_interval) or args.request_interval < 7:
        parser.error("--request-interval must be finite and at least 7 seconds")
    if args.validate_only:
        print(f"Validated {len(load_golden(args.dataset))} golden examples (no API calls).")
        return
    from eval.groq_client import QuotaCooldownError

    try:
        print(json.dumps(run(args), indent=2))
    except QuotaCooldownError as exc:
        parser.exit(1, f"Evaluation paused: {exc}\nUse --predictions with the saved answers.\n")
    except KeyboardInterrupt:
        parser.exit(130, "Evaluation stopped. Saved predictions/checkpoints are preserved.\n")


if __name__ == "__main__":
    main()
