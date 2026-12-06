"""Shared fixtures: the app with fake OpenAI and Pinecone clients, so tests never call external services."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core.clients import get_openai_client, get_pinecone_client, get_pinecone_index
from app.core.config import Settings, get_settings
from app.main import app

DIMENSION = 3


class FakeEmbeddings:
    def __init__(self):
        self.calls: list[list[str]] = []

    def create(self, model, input):
        self.calls.append(list(input))
        data = [SimpleNamespace(index=i, embedding=[float(len(text)), 0.0, 1.0]) for i, text in enumerate(input)]
        return SimpleNamespace(data=list(reversed(data)))  # out of order on purpose


class FakeCompletions:
    def __init__(self):
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content="fake answer")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeOpenAI:
    def __init__(self):
        self.embeddings = FakeEmbeddings()
        self.chat = SimpleNamespace(completions=FakeCompletions())


class FakeIndex:
    def __init__(self):
        self.vectors: list[dict] = []
        self.queries: list[dict] = []

    def upsert(self, vectors, namespace, **kwargs):
        self.vectors.extend(vectors)
        return SimpleNamespace(upserted_count=len(vectors))

    def query(self, **kwargs):
        self.queries.append(kwargs)
        matches = [
            SimpleNamespace(id=v["id"], score=0.9, metadata=v.get("metadata")) for v in self.vectors[: kwargs["top_k"]]
        ]
        return SimpleNamespace(matches=matches)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        api_openai_key="test",
        api_pinecone_key="test",
        pinecone_index_host="https://test.pinecone.io",
        embedding_dimension=DIMENSION,
        chunk_size=50,
        chunk_overlap=10,
        embedding_batch_size=2,
    )


@pytest.fixture
def fake_openai() -> FakeOpenAI:
    return FakeOpenAI()


@pytest.fixture
def fake_index() -> FakeIndex:
    return FakeIndex()


@pytest.fixture
def client(settings, fake_openai, fake_index):
    app.dependency_overrides = {
        get_settings: lambda: settings,
        get_openai_client: lambda: fake_openai,
        get_pinecone_index: lambda: fake_index,
        get_pinecone_client: lambda: None,
    }
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides = {}


def make_pdf(text: str) -> bytes:
    """Build a minimal one-page PDF containing `text`."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref_start = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref_start)
    return pdf
