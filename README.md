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
