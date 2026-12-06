"""Embedding generation with the OpenAI API."""

from openai import OpenAI


def embed_texts(client: OpenAI, texts: list[str], model: str, batch_size: int = 100) -> list[list[float]]:
    """Embed many texts, sending them in batches (one request per batch)."""
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.embeddings.create(model=model, input=batch)
        # The API may return items out of order; sort by their index.
        embeddings.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
    return embeddings


def embed_text(client: OpenAI, text: str, model: str) -> list[float]:
    return embed_texts(client, [text], model=model)[0]
