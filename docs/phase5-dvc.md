# Phase 5: DVC ingestion and indexing

## What this component does

`dvc.yaml` defines three stages: **fetch → chunk → index**.

| Stage | Existing code reused | Output |
| --- | --- | --- |
| fetch | `EdgarClient.list_filings` and `download_filing` | `data/raw/dvc_filings/` and its source manifest |
| chunk | `parse_file` and `chunk_document` | `data/processed/dvc_chunks.json` |
| index | `PineconeVectorStore.upsert_chunks` | Remote namespace and `data/processed/dvc_index_manifest.json` |

`params.yaml` selects MSFT fiscal years 2024 and 2025, chunk sizes, embedding model,
and indexing batch size. Chunk sizes and overlap are in **characters**, not tokens.
The raw manifest records the selected accession numbers and stable SEC URLs.
JSON output uses stable ordering, UTF-8 and LF newlines across operating systems.

DVC compares code, parameters and input hashes to decide which stages to rerun.
Raw filings and chunks belong in its cache; Git stores the pipeline definitions
and, after a real run, `dvc.lock`. Existing `.gitignore` rules already exclude data
and secrets. No existing ingestion, application or vector store behavior is changed.

## Run from PowerShell in the repository

Use the existing virtual environment. These setup commands are still pending if
DVC could not be installed in the execution environment:

```powershell
& .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dvc.txt
# Run init once, only when .dvc does not exist:
dvc init
dvc dag
dvc repro --dry
```

Activation matters: stage commands use `python`, which must resolve to `.venv`.
`--dry` previews commands without executing the stages or contacting SEC/Pinecone.

Configure `SEC_USER_AGENT` locally with a real contact email in an ignored `.env`.
Never put API keys or contact details in `params.yaml`, tracked data or Git.

```powershell
# Fetch and chunk; does not contact Pinecone:
dvc repro chunk
# After configuring PINECONE_API_KEY and PINECONE_INDEX_NAME locally:
dvc repro
# Inspect stage state and parameter changes:
dvc status
dvc params diff
```

The index must support the configured embedding model's dimensions (384 for the
default BGE model). The existing store may create the configured index if absent.
The first real embedding run may download the HuggingFace model.

## Protecting existing Pinecone data

Indexing uses a `dvc-` namespace derived from the chunks' contents and embedding
model name. It never targets the application's default namespace, deletes vectors,
or deletes indexes. Identical snapshots reuse the existing deterministic chunk IDs;
changed chunks or model names produce a different namespace. Old namespaces are
retained and consume storage.

The index manifest records the index name, namespace, model, chunks hash and
requested upsert count. This is not an independent check of remote vector counts.
Pinecone is an external side effect: the index stage deliberately reruns on each
full `dvc repro`, and its manifest is not cached. DVC cannot restore Pinecone state
from the local cache.

The app currently queries its default namespace. To retrieve this snapshot, pass
the manifest's namespace to `PineconeVectorStore.query`, using the same embedding
model. Connecting this to evaluation is a later Phase 5 component.

## Verification and current limits

```powershell
python -m pytest tests/test_dvc_pipeline.py -q
python -m pytest tests/ -q
python -m ruff check src/ tests/
```

The offline tests exercise fiscal-year selection, missing-year rejection before
downloads, placeholder-contact rejection, stable parsing/chunking with tables,
namespace changes for data/model changes, deterministic IDs through the real
vector store with a fake client/embedder, and failure handling. They never contact
SEC, HuggingFace or Pinecone.

The initial installation was blocked by DNS, then the user successfully installed
DVC 3.68.0 from their terminal. Initialization created `.dvc` and `.dvcignore`.
The execution environment could not write the shared Windows cache, so a local
`core.site_cache_dir` override was saved in ignored `.dvc/config.local`.
Initialization's automatic Git staging reported a repository ownership error;
no global Git trust settings were changed. The DVC metadata remains uncommitted.

`dvc dag` successfully recognizes fetch → chunk → index. The user-provided SEC
contact is configured in an ignored local `.env`. The user successfully ran
`dvc repro chunk` from their terminal after the agent's environment could not
resolve SEC hostnames. The resulting source manifest was inspected locally:

| Fiscal year | SEC accession |
| --- | --- |
| 2024 | 0000950170-24-087843 |
| 2025 | 0000950170-25-100235 |

The pipeline produced **879 chunks** and a real `dvc.lock` for fetch and chunk.
An independent repeat of `dvc repro chunk` skipped both unchanged stages and
reported that data and pipelines are up to date. `dvc status` reports the index
stage was initially pending. The user then completed a live indexing run from
their terminal: 879 requested upserts into
`dvc-c2769302a31e81abf327f3d00a414552`, with the real lock file updated. Local
manifest validation confirmed the chunks hash, namespace and matching counts.
Remote vector counts have not been independently verified; retrieval/evaluation
checks remain. The lifecycle test in `tests/test_dvc_lifecycle.py` separately checks
parameter changes and cache restoration using synthetic text in a disposable repo.

There is no shared DVC remote. Teammates need the cache or must regenerate the
files. Fetch selects the first matching annual filing per fiscal year from SEC's
recent submissions; it is not an immutable accession-pinned source definition.
Existing cached snapshots are identified by their data hashes, but a later forced
fetch could select another filing. Exact cross-machine replay also requires
pinning all package versions and the embedding model revision; this initial
university implementation does not lock those dependencies.

## Discussion explanation

“Git versions our code and pipeline settings. DVC tracks the downloaded reports
and processed chunks by their contents, and reruns affected stages when inputs
change. We reuse our existing parser, chunker and Pinecone store. Pinecone itself
is outside DVC's cache, so we repeat safe upserts into a snapshot-specific namespace
and record where the vectors were written.”

Reference: [DVC pipeline configuration](https://doc.dvc.org/user-guide/project-structure/dvcyaml-files).
