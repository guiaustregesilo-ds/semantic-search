"""Pinecone index management."""

from typing import Any

from pinecone import Pinecone, ServerlessSpec

from app.core.config import Settings


def create_index(client: Pinecone, settings: Settings, name: str) -> dict[str, Any]:
    index = client.create_index(
        name=name,
        dimension=settings.embedding_dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
    )
    return index.to_dict()


def list_indexes(client: Pinecone) -> list[dict[str, Any]]:
    return [index.to_dict() for index in client.list_indexes()]


def describe_index(client: Pinecone, name: str) -> dict[str, Any]:
    return client.describe_index(name=name).to_dict()
