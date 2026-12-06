"""External clients, created once and injected into routes with FastAPI `Depends`."""

from functools import lru_cache

from openai import OpenAI
from pinecone import Pinecone
from pinecone.index import Index

from app.core.config import get_settings


@lru_cache
def get_openai_client() -> OpenAI:
    return OpenAI(api_key=get_settings().api_openai_key)


@lru_cache
def get_pinecone_client() -> Pinecone:
    return Pinecone(api_key=get_settings().api_pinecone_key)


@lru_cache
def get_pinecone_index() -> Index:
    return get_pinecone_client().Index(host=get_settings().pinecone_index_host)
