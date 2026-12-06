"""Semantic search and question answering over the indexed documents."""

from typing import Annotated

from fastapi import APIRouter, Depends
from openai import OpenAI
from pinecone.index import Index

from app.core.clients import get_openai_client, get_pinecone_index
from app.core.config import Settings, get_settings
from app.schemas import AssistantResponse, QueryRequest, QueryResponse
from app.services.assistant_service import answer_question
from app.services.vector_store_service import search

router = APIRouter(prefix="/api", tags=["search"])


@router.post("/query", response_model=QueryResponse, summary="Semantic search")
def query(
    body: QueryRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    openai_client: Annotated[OpenAI, Depends(get_openai_client)],
    index: Annotated[Index, Depends(get_pinecone_index)],
):
    """Return the chunks most similar to the query."""
    matches = search(openai_client, index, settings, body.query, body.top_k, body.filter)
    return QueryResponse(matches=matches)


@router.post("/assistant", response_model=AssistantResponse, summary="Answer a question using the documents")
def assistant(
    body: QueryRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    openai_client: Annotated[OpenAI, Depends(get_openai_client)],
    index: Annotated[Index, Depends(get_pinecone_index)],
):
    """Retrieve the most relevant chunks and ask the LLM to answer based only on them."""
    matches = search(openai_client, index, settings, body.query, body.top_k, body.filter)
    answer = answer_question(openai_client, settings.chat_model, body.query, matches)
    return AssistantResponse(answer=answer, sources=matches)
