"""Reading and writing vectors in a Pinecone index."""

import uuid
from typing import Any

from openai import OpenAI
from pinecone.index import Index

from app.core.config import Settings
from app.schemas import Match
from app.services.embeddings_service import embed_text, embed_texts

TEXT_KEY = "text"


def upsert_chunks(
    openai_client: OpenAI,
    index: Index,
    settings: Settings,
    chunks: list[str],
    metadata: dict[str, Any] | None = None,
) -> int:
    """Embed the chunks and store them with their text and the given metadata. Returns the count stored."""
    if not chunks:
        return 0

    embeddings = embed_texts(
        openai_client, chunks, model=settings.embedding_model, batch_size=settings.embedding_batch_size
    )
    document_id = str(uuid.uuid4())
    vectors = [
        {
            "id": f"{document_id}#{position}",
            "values": values,
            "metadata": {
                **(metadata or {}),
                "document_id": document_id,
                "chunk_index": position,
                TEXT_KEY: chunk,
            },
        }
        for position, (chunk, values) in enumerate(zip(chunks, embeddings, strict=True))
    ]
    response = index.upsert(
        vectors=vectors,
        namespace=settings.pinecone_namespace,
        batch_size=settings.upsert_batch_size,
        show_progress=False,
    )
    return response.upserted_count


def search(
    openai_client: OpenAI,
    index: Index,
    settings: Settings,
    query: str,
    top_k: int | None = None,
    metadata_filter: dict[str, Any] | None = None,
) -> list[Match]:
    """Return the chunks most similar to the query."""
    vector = embed_text(openai_client, query, model=settings.embedding_model)
    response = index.query(
        vector=vector,
        top_k=top_k or settings.top_k,
        namespace=settings.pinecone_namespace,
        filter=metadata_filter,
        include_metadata=True,
    )
    matches = []
    for match in response.matches:
        metadata = dict(match.metadata or {})
        text = metadata.pop(TEXT_KEY, None)
        matches.append(Match(id=match.id, score=match.score, text=text, metadata=metadata))
    return matches
