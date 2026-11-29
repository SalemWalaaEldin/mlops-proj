# FinAgent MLOps — Walkthrough (Phases 1 & 2)

## Phase 2: Data Ingestion & Pinecone Indexing (Completed)

### Changes Made

- **Secrets Hygiene & Plan Docs:**
  - Moved your local API keys safely into `.env` (gitignored) and restored [.env.example](file:///D:/Downs/UNI/mlops%20proj/.env.example) to safe placeholders.
  - Updated [src/config.py](file:///D:/Downs/UNI/mlops%20proj/src/config.py) to default `embedding_model` to `BAAI/bge-small-en-v1.5` and generated [FinAgent_MLOps_Implementation_Plan.docx](file:///D:/Downs/UNI/mlops%20proj/docs/FinAgent_MLOps_Implementation_Plan.docx).
- **Dependencies:** Updated [pyproject.toml](file:///D:/Downs/UNI/mlops%20proj/pyproject.toml) and installed `httpx`, `beautifulsoup4`, `lxml`, `pymupdf`, `pdfplumber`, `pinecone`, and `sentence-transformers` in `.venv`.
- **Ingestion Tier:**
  - [edgar_client.py](file:///D:/Downs/UNI/mlops%20proj/src/ingestion/edgar_client.py) — `EdgarClient` resolving tickers to CIKs, listing `10-K` / `10-Q` filings, and downloading primary documents with SEC fair-access rate limiting and `SEC_USER_AGENT` validation.
  - [parser.py](file:///D:/Downs/UNI/mlops%20proj/src/ingestion/parser.py) — `parse_html`, `parse_pdf`, and `parse_file` extracting clean text, converting HTML/PDF tables to Markdown tables, and supporting an optional OCR hook (`rapidocr-onnxruntime`) for scanned PDF pages.
  - [chunker.py](file:///D:/Downs/UNI/mlops%20proj/src/ingestion/chunker.py) — `chunk_document` preserving sentences and Markdown tables intact while tagging financial sections (`MD&A`, `Risk Factors`, `Income Statement`, `Balance Sheet`, `Cash Flows`, `Financial Notes`).
  - [pipeline.py](file:///D:/Downs/UNI/mlops%20proj/src/ingestion/pipeline.py) — `ingest_local_file` and `ingest_from_edgar` orchestrating end-to-end parsing, chunking, and Pinecone upserts.
- **Indexing Tier:**
  - [pinecone_store.py](file:///D:/Downs/UNI/mlops%20proj/src/indexing/pinecone_store.py) — `HuggingFaceEmbedder` (`BAAI/bge-small-en-v1.5`) and `PineconeVectorStore` handling automatic serverless index creation (`cosine`), deterministic chunk IDs (`build_chunk_id`), batched upserts, and metadata-filtered semantic search.
- **Tests Added:** [test_edgar_client.py](file:///D:/Downs/UNI/mlops%20proj/tests/test_edgar_client.py), [test_parser.py](file:///D:/Downs/UNI/mlops%20proj/tests/test_parser.py), [test_chunker.py](file:///D:/Downs/UNI/mlops%20proj/tests/test_chunker.py), [test_pinecone_store.py](file:///D:/Downs/UNI/mlops%20proj/tests/test_pinecone_store.py).

### Verification Results

- **Unit & Integration Tests (Mocked HTTP/Pinecone):** `.\.venv\Scripts\pytest.exe tests/ -v` — **13 passed in 2.06s** (0 warnings).
- **Linter:** `.\.venv\Scripts\ruff.exe check src/ tests/` — **All checks passed!**

# Phase 3 – LangGraph Financial Analysis Agent

## Overview

Phase 3 introduces an AI-powered financial analysis agent using LangGraph. The agent processes user questions, determines the appropriate retrieval strategy, retrieves relevant financial document chunks from Pinecone, and generates answers grounded in the retrieved information.

## Technologies Used

- **LangGraph:** Workflow orchestration.
- **Groq:** Large Language Model inference.
- **Pinecone:** Vector database for financial document retrieval.
- **HuggingFace Sentence Transformers:** Text embeddings.
- **LangSmith:** Agent tracing and observability.

## Agent Workflow

The agent follows these main steps:

1. **Query Planning:** The LLM analyzes the user's question and determines its intent and the required financial documents.
2. **Document Retrieval:** The system searches Pinecone for relevant document chunks using vector similarity and metadata filters.
3. **Answer Generation:** The LLM generates an answer based on the retrieved financial information.
4. **Citation Generation:** The system provides references to the documents and sections used to generate the answer.

The agent supports both single-document financial questions and comparison queries involving multiple documents.

## Agent Testing

Automated tests were implemented to verify:

- Query planning and document retrieval.
- Comparison queries using separate retrieval targets.
- Handling cases where no relevant documents are retrieved.

Manual testing was also performed using the Groq API and indexed Microsoft SEC filings.

LangSmith was used to inspect agent execution traces and monitor the workflow.

---

# Phase 4 – API and User Interface

## Overview

Phase 4 introduces an application layer that allows users to interact with the financial analysis agent through a REST API and a graphical dashboard.

The implementation consists of two main components:

1. FastAPI backend.
2. Streamlit frontend.

## 1. FastAPI Backend

FastAPI provides the communication layer between the user interface and the existing financial analysis components.

### Implemented Endpoints

**GET /health**

Checks whether the backend is running.

Example response:

```json
{
  "status": "healthy"
}
```

**POST /query**

Accepts a financial question, sends it to the LangGraph agent, and returns the generated answer, query intent, and citations.

Example request:

```json
{
  "question": "What was Microsoft's revenue in fiscal year 2025?"
}
```

**POST /ingest**

Supports two ingestion methods:

- SEC EDGAR ingestion using a company ticker, filing type, and filing limit.
- Local financial document uploads in PDF or HTML format.

The endpoint processes the submitted documents and indexes their chunks in Pinecone.

### API Validation and Error Handling

Pydantic models are used to validate incoming requests and structure API responses.

The API also handles invalid inputs, missing files, unsupported file formats, and processing failures.

## 2. Streamlit Dashboard

Streamlit provides a graphical interface for interacting with FinAgent MLOps.

The dashboard contains two main sections.

### Document Ingestion

Users can:

- Enter a company ticker.
- Select SEC filing types (10-K or 10-Q).
- Specify the number of filings to retrieve.
- Download and index SEC filings.
- Upload local PDF or HTML financial documents.
- View ingestion results.

### Financial Analysis

Users can:

- Enter financial questions.
- Submit questions to the backend.
- View generated answers.
- View the detected query intent.
- Expand and inspect the citations associated with the answers.

The dashboard communicates with FastAPI through HTTP requests.

## 3. Application Architecture

The application follows this communication flow:

1. The user interacts with the Streamlit dashboard.
2. Streamlit sends an HTTP request to FastAPI.
3. FastAPI processes the request and calls the appropriate ingestion pipeline or LangGraph agent.
4. The agent retrieves relevant information from Pinecone and generates an answer using Groq.
5. FastAPI returns the result to Streamlit.
6. Streamlit displays the answer and its citations.

## 4. Running the Application

### Environment Setup

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install project dependencies:

```powershell
python -m pip install -e ".[dev]"
```

### Starting the Backend

Run:

```powershell
uvicorn src.api.main:app --reload --port 8000
```

The backend runs at:

http://127.0.0.1:8000

Interactive API documentation is available at:

http://127.0.0.1:8000/docs

### Starting the Frontend

Open a second terminal and activate the virtual environment.

Run:

```powershell
streamlit run src/ui/app.py
```

The dashboard is available at:

http://localhost:8501

Both terminals must remain running while using the application.

---

# 5. Testing and Validation

## Automated Testing

The project automated tests cover the configuration, document ingestion, parsing, chunking, Pinecone integration, agent workflow, and API functionality.

The final automated test execution produced:

**21 passed**

The test distribution was:

| Test Module      |  Tests |
| ---------------- | -----: |
| Agent            |      3 |
| Chunker          |      3 |
| Configuration    |      4 |
| SEC EDGAR Client |      2 |
| Document Parser  |      2 |
| Pinecone Store   |      2 |
| FastAPI          |      5 |
| **Total**        | **21** |

## Code Quality

Ruff was used to check the project for import organization and code quality issues.

Command:

```powershell
python -m ruff check src/ tests/
```

Result:

```text
All checks passed!
```

Python compilation was also verified using:

```powershell
python -m compileall src tests
```

No compilation errors were encountered.

## Manual API Testing

The following operations were tested through the FastAPI Swagger interface:

- Health endpoint availability.
- Financial question submission.
- SEC filing ingestion.
- Local PDF document upload.
- Invalid request validation.

The API returned the expected responses during testing.

## Frontend Testing

The Streamlit dashboard was tested to verify:

- Successful backend connectivity.
- SEC filing ingestion through the dashboard.
- Local financial document uploads.
- Financial question submission.
- Display of generated answers and citations.

## End-to-End Integration

The application was tested with the actual backend and configured external services.

The integration verifies communication between Streamlit, FastAPI, LangGraph, Groq, and Pinecone.

LangSmith tracing was also used to inspect agent executions.

---

# 6. Final Result

Phases 3 and 4 complete the financial analysis agent and its application interface.

The resulting system allows users to ingest financial documents, index their contents, ask financial questions, and receive AI-generated answers supported by document citations.

The project combines document processing, vector search, LLM-based reasoning, workflow orchestration, API development, and frontend integration into one MLOps application.
