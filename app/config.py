from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "kubeguide_runbooks"

    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"

    runbooks_dir: Path = Path("data/runbooks")
    chunk_size: int = 800
    chunk_overlap: int = 0

    phoenix_collector_endpoint: str = "http://localhost:4317"
    phoenix_ui_url: str = "http://localhost:6006"
    api_base_url: str = "http://localhost:8000"


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
