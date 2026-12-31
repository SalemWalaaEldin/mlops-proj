# FinAgent MLOps

**FinAgent** is a Retrieval-Augmented Generation (RAG) system designed to analyze and compare financial documents, particularly company financial reports. It allows users to ask questions about financial data and receive answers grounded in retrieved documents, with supporting references.

The project combines LLM-powered analysis with an MLOps workflow to support reliable document retrieval, experiment tracking, evaluation, and application deployment.

### Tech Stack

- **LangGraph:** Orchestrates the financial analysis workflow.
- **Groq:** Provides fast LLM inference.
- **Pinecone:** Stores and retrieves document embeddings.
- **Hugging Face:** Provides text embedding models.
- **LangSmith:** Tracks and monitors agent executions.
- **FastAPI:** Handles backend services and API requests.
- **Streamlit:** Provides an interactive user dashboard.
---

## Phase 1 – Project Setup

### Quickstart

Follow these steps to set up the project locally.

**1. Configure environment variables**

Copy `.env.example` and rename the copy to `.env`. Add your API keys and required configuration:

- `GROQ_API_KEY`
- `PINECONE_API_KEY`
- `LANGCHAIN_API_KEY`
- `SEC_USER_AGENT`

**2. Activate the virtual environment**

Run the following command in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

**3. Run tests and linting**

Verify that the project is working correctly and check the code quality:

```powershell
pytest tests/ -v
ruff check src/ tests/
```

---

## Phase 3 – LangGraph Financial Analysis Agent

FinAgent uses **LangGraph** to organize the financial analysis process into a structured workflow. Instead of handling everything in a single LLM call, the agent follows a series of steps to retrieve relevant information and generate grounded answers.

### Main Components

- **Groq:** Handles language model inference and answer generation.
- **Pinecone:** Retrieves relevant financial document chunks.
- **Hugging Face:** Generates embeddings used for semantic search.
- **LangGraph:** Coordinates the different stages of the agent workflow.
- **LangSmith:** Provides execution tracing and helps monitor the agent's behavior.

### Agent Workflow

1. **Query Planning:** Analyzes the user's question and determines what information needs to be retrieved.
2. **Document Retrieval:** Searches the Pinecone vector database for relevant financial document sections.
3. **Answer Generation:** Uses the retrieved information to generate a relevant, context-aware answer.
4. **Citation Generation:** Provides supporting references to help users trace the information back to the source documents.

---

## Phase 4 – Application Layer

This phase introduces the application interfaces that allow users to interact with the financial analysis system.

### FastAPI Backend

FastAPI handles incoming requests and connects the application to the underlying financial analysis pipeline.

**Start the backend:**

```powershell
uvicorn src.api.main:app --reload --port 8000
```

**API documentation:**

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

**Available endpoints:**

- `GET /health` – Checks whether the backend is running.
- `POST /ingest` – Handles financial document ingestion.
- `POST /query` – Processes user questions through the analysis pipeline.

### Streamlit Dashboard

The project also includes a Streamlit dashboard that provides a user-friendly interface for interacting with FinAgent.

**Start the dashboard in a separate terminal:**

```powershell
streamlit run src/ui/app.py
```

**Open the dashboard:**

[http://localhost:8501](http://localhost:8501)

---

## Testing and Code Quality

Automated tests and code quality checks help ensure that the different components work as expected.

**Run the complete test suite:**

```powershell
python -m pytest tests/ -v
```

**Run linting with Ruff:**

```powershell
python -m ruff check src/ tests/
```

**Check Python files for compilation errors:**

```powershell
python -m compileall src tests
```

---

## Environment Variables

Before running the application, make sure the following environment variables are configured in your `.env` file:

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | API key for Groq services. |
| `GROQ_MODEL` | Specifies the LLM used for inference. |
| `PINECONE_API_KEY` | API key for the Pinecone vector database. |
| `LANGCHAIN_API_KEY` | API key for LangSmith tracing. |
| `SEC_USER_AGENT` | Identifies the application when accessing SEC EDGAR data. |

**Note:** Keep your `.env` file private. Never commit API keys or other sensitive credentials to the GitHub repository.

---

## Project Goal

FinAgent aims to make financial document analysis more accessible by combining document retrieval, language models, and structured agent workflows. The project also applies MLOps practices to improve the development, testing, evaluation, monitoring, and deployment of the system.

## Phase 5: MLOps lifecycle

The `phase-5` implementation adds a DVC fetch/chunk/index pipeline, a sourced
six-question RAGAS evaluation set, MLflow experiment logging, three Docker services
and GitHub Actions validation. See [the Phase 5 guide](docs/phase5-mlops.md) for
commands, discussion explanations and the distinction between offline checks and
live verification. See [the DVC guide](docs/phase5-dvc.md) for data versioning details.

```powershell
python -m pip install -r requirements-dvc.txt -r requirements-eval.txt
python -m pytest tests/ -q
python -m ruff check src/ tests/ eval/
python -m eval.run_eval --validate-only
docker compose config --quiet
```

Live evaluation requires a completed DVC indexing run, configured cloud keys and
a running MLflow server. Container builds need a running Docker engine and network
access. No real RAGAS results or successful container builds are claimed until
those checks complete.
