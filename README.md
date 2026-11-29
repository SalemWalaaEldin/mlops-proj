# FinAgent MLOps

A RAG-Based Financial Document Analysis & Comparison System built with **LangGraph**, **Pinecone**, **Groq**, **LangSmith**, **FastAPI**, **Streamlit**, **DVC**, **MLflow**, **RAGAS**, and **Docker**.

## Quickstart (Phase 1)

1. Copy `.env.example` to `.env` and fill in your API keys (`GROQ_API_KEY`, `PINECONE_API_KEY`, `LANGCHAIN_API_KEY`, `SEC_USER_AGENT`).
2. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Run tests and linting:
   ```powershell
   pytest tests/ -v
   ruff check src/ tests/
   ```

# Phase 3 - LangGraph Financial Analysis Agent

The application uses LangGraph to orchestrate financial document analysis.

Components:
- Groq: LLM inference.
- Pinecone: Vector database and retrieval.
- HuggingFace: Text embeddings.
- LangGraph: Workflow orchestration.
- LangSmith: Execution tracing.

Workflow:
1. Query planning.
2. Financial document retrieval.
3. Grounded answer generation.
4. Citation generation.

# Phase 4 - Application Layer

## FastAPI Backend

Start the backend:

```powershell
uvicorn src.api.main:app --reload --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

Endpoints:
- GET /health
- POST /ingest
- POST /query

## Streamlit Dashboard

Start the dashboard in another terminal:

```powershell
streamlit run src/ui/app.py
```

Dashboard:

http://localhost:8501

## Testing

Run all automated tests:

```powershell
python -m pytest tests/ -v
```

Run linting:

```powershell
python -m ruff check src/ tests/
```

Compile Python files:

```powershell
python -m compileall src tests
```

## Environment Variables

Copy `.env.example` to `.env` and configure:
- GROQ_API_KEY
- GROQ_MODEL
- PINECONE_API_KEY
- LANGCHAIN_API_KEY
- SEC_USER_AGENT

Never commit `.env` or expose API credentials.