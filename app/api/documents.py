"""Document ingestion: PDF upload, text extraction, chunking and indexing."""

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from openai import OpenAI
from pinecone.index import Index

from app.core.clients import get_openai_client, get_pinecone_index
from app.core.config import Settings, get_settings
from app.schemas import ChunksResponse, ExtractResponse, TextRequest, UpsertResponse
from app.services.document_service import extract_text_from_pdf, split_text_into_chunks
from app.services.vector_store_service import upsert_chunks

router = APIRouter(prefix="/api/documents", tags=["documents"])

PDF_CONTENT_TYPES = {"application/pdf", "application/x-pdf"}


def read_pdf_upload(file: UploadFile, settings: Settings) -> bytes:
    if file.content_type not in PDF_CONTENT_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only PDF files are accepted")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"File larger than {settings.max_upload_mb} MB")
    return data


def parse_metadata(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        metadata = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"metadata is not valid JSON: {exc}") from exc
    if not isinstance(metadata, dict):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "metadata must be a JSON object")
    return metadata


@router.post("", response_model=UpsertResponse, status_code=status.HTTP_201_CREATED, summary="Index a PDF")
def upload_document(
    settings: Annotated[Settings, Depends(get_settings)],
    openai_client: Annotated[OpenAI, Depends(get_openai_client)],
    index: Annotated[Index, Depends(get_pinecone_index)],
    file: UploadFile = File(...),
    metadata: str | None = Form(default=None, description='Optional JSON object, e.g. {"author": "Jane"}'),
):
    """Extract the text of a PDF, split it into chunks, embed them and store them in Pinecone."""
    extra_metadata = parse_metadata(metadata)
    text = extract_text_from_pdf(read_pdf_upload(file, settings))
    chunks = split_text_into_chunks(text, settings.chunk_size, settings.chunk_overlap)
    upserted = upsert_chunks(
        openai_client, index, settings, chunks, metadata={**extra_metadata, "source": file.filename or "unknown"}
    )
    return UpsertResponse(filename=file.filename, chunks=len(chunks), upserted=upserted)


@router.post("/extract", response_model=ExtractResponse, summary="Extract text from a PDF")
def extract_text(settings: Annotated[Settings, Depends(get_settings)], file: UploadFile = File(...)):
    text = extract_text_from_pdf(read_pdf_upload(file, settings))
    return ExtractResponse(filename=file.filename, characters=len(text), text=text)


@router.post("/chunks", response_model=ChunksResponse, summary="Split text into chunks")
def split_text(body: TextRequest, settings: Annotated[Settings, Depends(get_settings)]):
    chunks = split_text_into_chunks(body.text, settings.chunk_size, settings.chunk_overlap)
    return ChunksResponse(count=len(chunks), chunks=chunks)
