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

## Next Step
Ready to start **Phase 3: LangGraph Agent (`ChatGroq` + Pinecone metadata-filtered retrieval + inline citations + LangSmith tracing)** when you give the go-ahead.
