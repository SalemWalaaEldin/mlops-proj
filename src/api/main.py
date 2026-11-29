
"""FastAPI backend for the FinAgent MLOps application."""

import logging
from dataclasses import asdict, is_dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from pydantic import BaseModel, Field

from src.agent.graph import build_agent
from src.config import Settings, get_settings
from src.indexing.pinecone_store import PineconeVectorStore
from src.ingestion.pipeline import ingest_from_edgar, ingest_local_file

logger = logging.getLogger(__name__)

app = FastAPI(
    title="FinAgent MLOps API",
    description="Financial document analysis and comparison API.",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    """Request model for financial questions."""

    question: str = Field(min_length=3, max_length=4000)


class QueryResponse(BaseModel):
    """Response model for financial answers."""

    answer: str
    intent: str
    citations: list[str]


class IngestResponse(BaseModel):
    """Response model for document ingestion."""

    status: str
    documents: list[dict[str, Any]]


@lru_cache
def get_vector_store() -> PineconeVectorStore:
    """Create and cache the Pinecone vector store."""
    return PineconeVectorStore(settings=get_settings())


@lru_cache
def get_finagent() -> Any:
    """Create and cache the LangGraph agent."""
    settings = get_settings()
    store = get_vector_store()
    return build_agent(settings=settings, store=store)


def serialize_result(result: Any) -> dict[str, Any]:
    """Convert ingestion results into JSON-compatible dictionaries."""
    if is_dataclass(result):
        return asdict(result)

    if isinstance(result, dict):
        return result

    if hasattr(result, "model_dump"):
        return result.model_dump()

    if hasattr(result, "__dict__"):
        return vars(result)

    return {"result": str(result)}


def serialize_results(results: Any) -> list[dict[str, Any]]:
    """Normalize ingestion results into a list."""
    if results is None:
        return []

    if isinstance(results, (list, tuple)):
        return [serialize_result(item) for item in results]

    return [serialize_result(results)]


@app.get("/health")
def health_check() -> dict[str, str]:
    """Check whether the API is running."""
    return {"status": "healthy"}


@app.post("/query", response_model=QueryResponse)
def query_agent(
    request: QueryRequest,
    agent: Any = Depends(get_finagent),
) -> QueryResponse:
    """Run a financial question through the LangGraph agent."""
    try:
        result = agent.invoke({"query": request.question})

        return QueryResponse(
            answer=result.get("answer", ""),
            intent=result.get("intent", "unknown"),
            citations=result.get("citations", []),
        )

    except Exception as exc:
        logger.exception("Financial analysis failed")
        raise HTTPException(
            status_code=500,
            detail="Financial analysis failed. Check the backend logs.",
        ) from exc


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents(
    ticker: str = Form(..., min_length=1),
    form_type: str = Form("10-K"),
    limit: int = Form(3, ge=1, le=10),
    year: int | None = Form(None),
    document_type: str = Form("10-K"),
    file: UploadFile | None = File(None),
    settings: Settings = Depends(get_settings),
    store: PineconeVectorStore = Depends(get_vector_store),
) -> IngestResponse:
    """Ingest SEC filings or an uploaded financial document."""

    ticker = ticker.strip().upper()

    if not ticker.isalnum():
        raise HTTPException(
            status_code=400,
            detail="Ticker must contain only letters and numbers.",
        )

    temp_path: Path | None = None

    try:
        if file is not None:
            if year is None:
                raise HTTPException(
                    status_code=400,
                    detail="Year is required when uploading a document.",
                )

            suffix = Path(file.filename or "").suffix.lower()

            if suffix not in {".pdf", ".html", ".htm"}:
                raise HTTPException(
                    status_code=400,
                    detail="Only PDF and HTML documents are supported.",
                )

            content = file.file.read()

            if not content:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is empty.",
                )

            if len(content) > 25 * 1024 * 1024:
                raise HTTPException(
                    status_code=400,
                    detail="Maximum upload size is 25 MB.",
                )

            with NamedTemporaryFile(
                suffix=suffix,
                delete=False,
            ) as temp_file:
                temp_file.write(content)
                temp_path = Path(temp_file.name)

            results = ingest_local_file(
                file_path=str(temp_path),
                company_ticker=ticker,
                year=year,
                document_type=document_type,
                store=store,
                settings=settings,
            )

        else:
            results = ingest_from_edgar(
                ticker=ticker,
                form_types=(form_type,),
                limit=limit,
                store=store,
                settings=settings,
            )

        return IngestResponse(
            status="success",
            documents=serialize_results(results),
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Document ingestion failed")
        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed. Check the backend logs.",
        ) from exc

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)