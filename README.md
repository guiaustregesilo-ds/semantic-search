# Semantic Search API

A **FastAPI** service for semantic search and question answering (RAG) over PDF documents, using **OpenAI** for embeddings and answer generation and **Pinecone** as the vector database.

## How it works

```
Indexing:    PDF ──► text extraction ──► overlapping chunks ──► embeddings (OpenAI) ──► Pinecone
                                                                                 (text + metadata)

Query:       question ──► embedding ──► Pinecone search (top-k) ──► most similar chunks
                                                                      │
Assistant:                                                            └──► LLM answers using only those chunks
```

1. The uploaded PDF's text is extracted with `pypdf` and split into overlapping character windows, so context isn't lost at chunk boundaries.
2. Each chunk is embedded with `text-embedding-3-small` (in batches) and stored in Pinecone together with its text and any metadata provided.
3. At query time, the question is embedded and Pinecone returns the closest chunks (cosine similarity), with optional metadata filtering.
4. The assistant endpoint sends those chunks to `gpt-4o-mini`, which is instructed to answer **only** from them, and returns the sources it used.

## Stack

- Python 3.11+, FastAPI, Pydantic v2, pydantic-settings
- OpenAI (embeddings and chat completions)
- Pinecone (serverless index)
- pytest and ruff

## Project structure

```
app/
├── main.py                  # app setup, routers and error handling
├── schemas.py               # request/response models
├── core/
│   ├── config.py            # settings from environment variables
│   ├── clients.py           # OpenAI/Pinecone clients (injected with Depends)
│   └── security.py          # optional X-API-Key authentication
├── api/                     # routes (HTTP layer)
│   ├── documents.py
│   ├── search.py
│   ├── embeddings.py
│   └── indexes.py
└── services/                # business logic, independent of HTTP
    ├── document_service.py
    ├── embeddings_service.py
    ├── vector_store_service.py
    ├── assistant_service.py
    └── index_service.py
tests/                       # tests with fake clients (no external API calls)
```

## Getting started

**Requirements:** Python 3.11+, an OpenAI API key and a Pinecone account.

```bash
python -m venv venv
# Windows: venv\Scripts\activate    |    Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # fill in your keys and index host
uvicorn app.main:app --reload
```

Interactive API docs are available at http://localhost:8000/docs.

If you don't have an index yet, create one with `POST /api/indexes` and copy the `host` from the response into `PINECONE_INDEX_HOST` in your `.env`.

## Configuration

| Variable | Required | Default | Description |
|---|---|---|---|
| `API_OPENAI_KEY` | yes | | OpenAI API key |
| `API_PINECONE_KEY` | yes | | Pinecone API key |
| `PINECONE_INDEX_HOST` | yes | | Host of the index used for storage and queries |
| `PINECONE_NAMESPACE` | | `semantic-search` | Vector namespace |
| `EMBEDDING_MODEL` | | `text-embedding-3-small` | Embedding model |
| `EMBEDDING_DIMENSION` | | `1536` | Dimension used when creating indexes |
| `CHAT_MODEL` | | `gpt-4o-mini` | Assistant model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | | `1000` / `200` | Chunk size and overlap (characters) |
| `TOP_K` | | `5` | Default number of results |
| `MAX_UPLOAD_MB` | | `20` | Maximum PDF size |
| `SERVICE_API_KEY` | | | When set, every route requires the `X-API-Key` header |

## Endpoints

| Method | Route | Description |
|---|---|---|
| `POST` | `/api/documents` | Index a PDF (multipart: `file` and optional JSON `metadata`) |
| `POST` | `/api/documents/extract` | Extract text from a PDF only |
| `POST` | `/api/documents/chunks` | Split text into chunks only |
| `POST` | `/api/query` | Semantic search |
| `POST` | `/api/assistant` | Answer a question based on the documents |
| `POST` | `/api/embeddings` | Generate an embedding for a text |
| `POST` / `GET` | `/api/indexes` | Create / list Pinecone indexes |
| `GET` | `/api/indexes/{name}` | Describe an index |
| `GET` | `/health` | Health check |

### Examples

Index a PDF with metadata:

```bash
curl -X POST http://localhost:8000/api/documents \
  -F "file=@contract.pdf;type=application/pdf" \
  -F 'metadata={"client": "ACME", "year": 2026}'
```

```json
{ "filename": "contract.pdf", "chunks": 42, "upserted": 42 }
```

Ask the assistant, filtering by metadata:

```bash
curl -X POST http://localhost:8000/api/assistant \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the early termination fee?", "filter": {"client": "ACME"}}'
```

```json
{
  "answer": "The early termination fee is 20% of the remaining contract value.",
  "sources": [
    { "id": "6f1c...#12", "score": 0.83, "text": "...", "metadata": { "source": "contract.pdf", "client": "ACME", "chunk_index": 12 } }
  ]
}
```

## Tests and code quality

```bash
pip install -r requirements-dev.txt
pytest
ruff check . && ruff format --check .
```

The tests replace OpenAI and Pinecone with fake clients through `app.dependency_overrides`, so they run offline and at no cost.

## Roadmap

- Token- or sentence-based chunking instead of characters
- OCR for scanned PDFs
- Deleting and re-indexing documents by `document_id`
- Dockerfile and CI (GitHub Actions running tests and lint)
