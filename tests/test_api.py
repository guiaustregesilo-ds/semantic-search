import json

from tests.conftest import make_pdf

PDF_TEXT = "The refund policy allows returns within thirty days of purchase for any reason at all."


def upload(client, text=PDF_TEXT, metadata=None, content_type="application/pdf"):
    data = {"metadata": json.dumps(metadata)} if metadata is not None else {}
    return client.post("/api/documents", files={"file": ("policy.pdf", make_pdf(text), content_type)}, data=data)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_indexes_chunks_with_text_and_metadata(client, fake_index, fake_openai):
    response = upload(client, metadata={"author": "Jane"})

    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "policy.pdf"
    assert body["chunks"] == body["upserted"] == len(fake_index.vectors) > 1

    metadata = fake_index.vectors[0]["metadata"]
    assert metadata["author"] == "Jane"
    assert metadata["source"] == "policy.pdf"
    assert metadata["text"] == PDF_TEXT[:50]
    # embeddings are sent in batches of 2 and matched back to the right chunk
    assert all(len(call) <= 2 for call in fake_openai.embeddings.calls)
    assert all(v["values"][0] == len(v["metadata"]["text"]) for v in fake_index.vectors)


def test_upload_rejects_non_pdf(client):
    assert upload(client, content_type="text/plain").status_code == 415


def test_upload_rejects_invalid_metadata(client):
    response = client.post(
        "/api/documents",
        files={"file": ("policy.pdf", make_pdf(PDF_TEXT), "application/pdf")},
        data={"metadata": "{not json"},
    )
    assert response.status_code == 422


def test_upload_rejects_pdf_without_text(client):
    assert upload(client, text="").status_code == 422


def test_query_returns_matches_with_text(client, fake_index):
    upload(client)

    response = client.post("/api/query", json={"query": "refund", "top_k": 2, "filter": {"author": "Jane"}})

    assert response.status_code == 200
    matches = response.json()["matches"]
    assert len(matches) == 2
    assert matches[0]["text"] == PDF_TEXT[:50]
    assert "text" not in matches[0]["metadata"]
    assert fake_index.queries[0]["filter"] == {"author": "Jane"}


def test_assistant_answers_from_retrieved_chunks(client, fake_openai):
    upload(client)

    response = client.post("/api/assistant", json={"query": "What is the refund policy?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "fake answer"
    assert body["sources"]
    prompt = fake_openai.chat.completions.calls[0]["messages"][1]["content"]
    assert PDF_TEXT[:50] in prompt


def test_assistant_without_documents_does_not_call_llm(client, fake_openai):
    response = client.post("/api/assistant", json={"query": "anything"})

    assert response.status_code == 200
    assert response.json()["sources"] == []
    assert fake_openai.chat.completions.calls == []


def test_chunks_endpoint(client):
    response = client.post("/api/documents/chunks", json={"text": "x" * 120})
    assert response.json()["count"] == 3


def test_api_key_is_required_when_configured(client, settings):
    settings.service_api_key = "secret"

    assert client.post("/api/query", json={"query": "q"}).status_code == 401
    ok = client.post("/api/query", json={"query": "q"}, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200


def test_pinecone_client_error_is_passed_through(client, fake_index):
    from pinecone.exceptions import NotFoundException

    def raise_not_found(**kwargs):
        raise NotFoundException("index not found", status_code=404)

    fake_index.query = raise_not_found
    assert client.post("/api/query", json={"query": "q"}).status_code == 404


def test_openai_failure_returns_502(client, fake_openai):
    import httpx
    import openai

    def fail(**kwargs):
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))

    fake_openai.embeddings.create = fail
    assert client.post("/api/embeddings", json={"text": "hello"}).status_code == 502
