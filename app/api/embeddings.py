"""Embedding generation (useful for debugging)."""

from typing import Annotated

from fastapi import APIRouter, Depends
from openai import OpenAI

from app.core.clients import get_openai_client
from app.core.config import Settings, get_settings
from app.schemas import EmbeddingResponse, TextRequest
from app.services.embeddings_service import embed_text

router = APIRouter(prefix="/api/embeddings", tags=["embeddings"])


@router.post("", response_model=EmbeddingResponse, summary="Create an embedding with OpenAI")
def create_embedding(
    body: TextRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    openai_client: Annotated[OpenAI, Depends(get_openai_client)],
):
    embedding = embed_text(openai_client, body.text, model=settings.embedding_model)
    return EmbeddingResponse(model=settings.embedding_model, dimension=len(embedding), embedding=embedding)
