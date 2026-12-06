"""Application settings loaded from environment variables (and `.env`)."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Credentials
    api_openai_key: str
    api_pinecone_key: str

    # Pinecone
    pinecone_index_host: str
    pinecone_namespace: str = "semantic-search"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # OpenAI
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536
    chat_model: str = "gpt-4o-mini"

    # Ingestion / retrieval
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    embedding_batch_size: int = Field(default=100, gt=0)
    upsert_batch_size: int = Field(default=100, gt=0)
    top_k: int = Field(default=5, gt=0, le=100)
    max_upload_mb: int = Field(default=20, gt=0)

    # API protection: when set, every request must send it in the X-API-Key header.
    service_api_key: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
