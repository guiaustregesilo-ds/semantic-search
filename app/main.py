"""FastAPI application: semantic search over PDF documents with OpenAI embeddings and Pinecone."""

import logging

import openai
from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import JSONResponse
from pinecone.exceptions import PineconeException

from app.api import documents, embeddings, indexes, search
from app.core.security import require_api_key
from app.services.document_service import DocumentError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("semantic_search")

app = FastAPI(
    title="Semantic Search API",
    description="Upload PDFs, index them in Pinecone and search or ask questions about them (RAG).",
    version="1.0.0",
)

for module in (documents, search, embeddings, indexes):
    app.include_router(module.router, dependencies=[Depends(require_api_key)])


@app.get("/health", tags=["health"], summary="Health check")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.exception_handler(DocumentError)
async def document_error_handler(_: Request, exc: DocumentError) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content={"detail": str(exc)})


@app.exception_handler(PineconeException)
async def pinecone_error_handler(_: Request, exc: PineconeException) -> JSONResponse:
    # Client errors (index not found, name already taken, invalid filter...) are passed through.
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and 400 <= status_code < 500 and status_code not in (401, 403):
        return JSONResponse(status_code=status_code, content={"detail": f"Pinecone: {exc}"})
    logger.exception("Pinecone request failed")
    return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content={"detail": "Vector database request failed"})


@app.exception_handler(openai.OpenAIError)
async def openai_error_handler(_: Request, exc: openai.OpenAIError) -> JSONResponse:
    logger.exception("OpenAI request failed")
    return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content={"detail": "Language model request failed"})
