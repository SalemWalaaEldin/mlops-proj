"""Centralized application configuration and LangSmith setup."""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM (Groq Cloud API)
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # Vector DB (Pinecone) & Embeddings
    pinecone_api_key: str = ""
    pinecone_index_name: str = "finagent-filings"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Observability (LangSmith)
    langchain_tracing_v2: bool = True
    langchain_api_key: str = ""
    langchain_project: str = "finagent-mlops"

    # SEC EDGAR API
    sec_user_agent: str = "FinAgentMLOps contact@example.com"

    # Experiment Tracking
    mlflow_tracking_uri: str = "http://localhost:5000"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


def configure_langsmith(settings: Settings | None = None) -> bool:
    """Export LangSmith environment variables when tracing is enabled and configured.

    Returns True if tracing was enabled, False otherwise.
    """
    cfg = settings or get_settings()
    if cfg.langchain_tracing_v2 and cfg.langchain_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = cfg.langchain_api_key
        os.environ["LANGCHAIN_PROJECT"] = cfg.langchain_project
        return True

    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return False
