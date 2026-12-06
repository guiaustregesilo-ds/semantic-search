"""Pinecone index management."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from pinecone import Pinecone

from app.core.clients import get_pinecone_client
from app.core.config import Settings, get_settings
from app.schemas import IndexCreateRequest
from app.services import index_service

router = APIRouter(prefix="/api/indexes", tags=["indexes"])


@router.post("", status_code=status.HTTP_201_CREATED, summary="Create a Pinecone index")
def create_index(
    body: IndexCreateRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[Pinecone, Depends(get_pinecone_client)],
) -> dict[str, Any]:
    return index_service.create_index(client, settings, body.name)


@router.get("", summary="List Pinecone indexes")
def list_indexes(client: Annotated[Pinecone, Depends(get_pinecone_client)]) -> list[dict[str, Any]]:
    return index_service.list_indexes(client)


@router.get("/{name}", summary="Describe a Pinecone index")
def describe_index(name: str, client: Annotated[Pinecone, Depends(get_pinecone_client)]) -> dict[str, Any]:
    return index_service.describe_index(client, name)
