"""Tests for application configuration and LangSmith setup."""

from __future__ import annotations

import os

from src.config import Settings, configure_langsmith, get_settings


def test_settings_defaults(monkeypatch) -> None:
    """Settings should provide expected defaults when env vars are unset."""
    for key in (
        "GROQ_MODEL",
        "PINECONE_INDEX_NAME",
        "LANGCHAIN_PROJECT",
        "EMBEDDING_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)
    assert settings.groq_model == "llama-3.3-70b-versatile"
    assert settings.pinecone_index_name == "finagent-filings"
    assert settings.langchain_project == "finagent-mlops"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"


def test_settings_env_overrides(monkeypatch) -> None:
    """Environment variables should override Settings defaults."""
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "custom-index")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")

    get_settings.cache_clear()
    settings = get_settings()
    assert settings.groq_model == "llama-3.1-8b-instant"
    assert settings.pinecone_index_name == "custom-index"
    assert settings.langchain_tracing_v2 is False
    get_settings.cache_clear()


def test_configure_langsmith_requires_api_key(monkeypatch) -> None:
    """LangSmith tracing should stay disabled if no API key is configured."""
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)

    settings = Settings(_env_file=None, langchain_tracing_v2=True, langchain_api_key="")
    assert configure_langsmith(settings) is False
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"


def test_configure_langsmith_enables_when_key_present(monkeypatch) -> None:
    """LangSmith env vars should be exported when tracing is enabled and key is set."""
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_PROJECT", raising=False)

    settings = Settings(
        _env_file=None,
        langchain_tracing_v2=True,
        langchain_api_key="ls-test-key",
        langchain_project="finagent-test",
    )
    assert configure_langsmith(settings) is True
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGCHAIN_API_KEY"] == "ls-test-key"
    assert os.environ["LANGCHAIN_PROJECT"] == "finagent-test"
