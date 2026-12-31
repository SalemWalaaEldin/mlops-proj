# Ali Kabbani: Phase 5 discussion guide

## My responsibility

“My part is the MLOps lifecycle. I made the data preparation reproducible with
DVC, evaluated the RAG answers using RAGAS, recorded experiments in MLflow,
containerized the services with Docker, and added GitHub Actions validation.”

## What is ready to demonstrate

| Component | What I implemented | Evidence |
| --- | --- | --- |
| DVC | Fetch, chunk and index stages with configurable parameters | Two Microsoft filings, 879 chunks, real `dvc.lock`, successful 879-vector upsert report |
| RAGAS | Faithfulness, context precision, context recall and answer relevancy | One complete real evaluation using all four metrics |
| MLflow | Parameters, data/code fingerprints, predictions and metric logging | Successful run `bc4dba5dd7074a35b20127cfbd8ac861` |
| Docker | Separate API, Streamlit and MLflow images; Compose networking/volumes/health checks | All three containers reported healthy |
| GitHub Actions | Linting, offline tests, dependency checks, DVC/Compose validation and three image builds | Workflow implemented; remote execution still requires a commit/push |

The accepted live demonstration is the successful **one-question evaluation**.
The six-question dataset remains available for future experiments. Completing the
larger run is not a prerequisite imposed by the project plan. Its interrupted run
must not be reported as a completed benchmark.

## A simple demonstration order

1. Show `dvc.yaml` and `params.yaml`. Explain fetch → chunk → index.
2. Run `python -m dvc status`. Fetch/chunk should be current; `index: always
   changed` is intentional because DVC cannot restore remote Pinecone state.
3. Run `docker compose ps`. Show the three healthy services.
4. Open MLflow at http://localhost:5000/#/experiments/1/runs/bc4dba5dd7074a35b20127cfbd8ac861.
   Show the successful run's metrics, parameters and prediction artifact.
5. Show `.github/workflows/ci.yml`; show the Actions result only if it has
   actually run after pushing the branch.
6. Show the automated test result: 64 tests passed; Ruff passed.

The website is at http://localhost:8501 and API docs at http://localhost:8000/docs.
Keep Docker Desktop running. Another live LLM question is optional and consumes
the same Groq quota. Public Vercel hosting is a separate deployment extension,
not a requirement named in the implementation plan.

## Explain the real results

Question: “What was MSFT's total revenue in fiscal 2024, in millions of US dollars?”

Reference: 245,122 million US dollars, checked against the downloaded SEC filing.

| Metric | Observed score | Meaning |
| --- | --- | --- |
| Faithfulness | 0.80 | The judge found most answer claims supported by the retrieved text |
| Context precision | Approximately 0.70 | Measures the usefulness and ranking of retrieved passages |
| Context recall | 1.00 | The retrieved text supported the reference answer's claims in this example |
| Answer relevancy | Approximately 0.802 | The answer was closely related to the question according to RAGAS |

These are judge-based scores on one example, not a general accuracy percentage.
The approximately 19.84-second agent latency includes deliberate request pacing.
RAGAS scoring time is separate from that agent latency.

## Questions the doctor may ask

**Why DVC if we already use Git?**
Git versions code and pipeline settings. DVC versions data outputs by content and
decides which stages need to rerun when code, inputs or parameters change.

**What does `dvc.lock` store?**
The commands, parameter values and dependency/output hashes from the actual run.
It identifies the dataset and processing configuration used.

**Does DVC version Pinecone itself?**
No. DVC caches raw reports and chunks locally. Pinecone is external. The index
manifest records the namespace, model and chunk hash, and indexing can repeat
idempotent upserts to restore that remote snapshot.

**How do you protect existing vectors?**
The DVC index stage uses a content-derived `dvc-*` namespace and deterministic
chunk IDs. It does not delete indexes/vectors or write to the app's default
namespace. The existing app still uses its original namespace; evaluation uses
the recorded snapshot explicitly.

**Why MLflow?**
It keeps experiment settings, scores and actual answers together, allowing us to
compare versions and inspect what produced a result.

**How do RAGAS and MLflow differ?**
RAGAS computes the quality metrics. MLflow records and displays the experiment.

**Why Docker Compose?**
It runs three separate services with reproducible environments and internal
networking. Volumes preserve data across container recreation. UI calls the API
using `http://api:8000` inside Docker.

**What does CI do?**
GitHub Actions runs Ruff and tests, checks integration imports/configuration and
builds all three images. It requires no cloud keys and does not call paid LLMs.
It validates builds without publishing images or deploying the app.

**Why did evaluation pause?**
The provider imposed a quota cooldown. Evaluation now shares request pacing
between the agent and judge, supports saved predictions and checkpoints completed
question scores. A long cooldown exits cleanly for a later resume.

**What remains?**
Run the workflow on GitHub after an authorized commit/push. A larger benchmark,
shared DVC remote and public hosting are future improvements. Keep the scope of
the one-question result explicit.

## Commands to keep ready

```powershell
python -m dvc dag
python -m dvc status
docker compose ps
python -m ruff check src/ tests/ eval/
python -m pytest tests/ -q
```

Avoid rerunning `dvc repro` or the live evaluation immediately before the
discussion: those commands perform external work and can consume provider quota.
