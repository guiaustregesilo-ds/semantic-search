"""Request and response models."""

from typing import Any

from pydantic import BaseModel, Field


class IndexCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=45, pattern=r"^[a-z0-9-]+$", examples=["semantic-search"])


class TextRequest(BaseModel):
    text: str = Field(min_length=1)


class EmbeddingResponse(BaseModel):
    model: str
    dimension: int
    embedding: list[float]


class ChunksResponse(BaseModel):
    count: int
    chunks: list[str]


class ExtractResponse(BaseModel):
    filename: str | None
    characters: int
    text: str


class UpsertResponse(BaseModel):
    filename: str | None
    chunks: int
    upserted: int


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, examples=["What is the refund policy?"])
    top_k: int | None = Field(default=None, gt=0, le=100)
    filter: dict[str, Any] | None = Field(default=None, examples=[{"author": "Jane"}])


class Match(BaseModel):
    id: str
    score: float
    text: str | None = None
    metadata: dict[str, Any] = {}


class QueryResponse(BaseModel):
    matches: list[Match]


class AssistantResponse(BaseModel):
    answer: str
    sources: list[Match]
