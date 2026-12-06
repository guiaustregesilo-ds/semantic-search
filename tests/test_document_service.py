import pytest

from app.services.document_service import DocumentError, extract_text_from_pdf, split_text_into_chunks
from tests.conftest import make_pdf


def test_chunks_cover_the_whole_text_with_overlap():
    text = "".join(str(i % 10) for i in range(25))
    chunks = split_text_into_chunks(text, chunk_size=10, overlap=3)

    assert chunks == [text[0:10], text[7:17], text[14:24], text[21:25]]
    assert all(len(chunk) <= 10 for chunk in chunks)


def test_no_redundant_trailing_chunk():
    chunks = split_text_into_chunks("a" * 1000, chunk_size=1000, overlap=200)
    assert chunks == ["a" * 1000]


def test_empty_text_has_no_chunks():
    assert split_text_into_chunks("   ", chunk_size=10, overlap=2) == []


@pytest.mark.parametrize(("chunk_size", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_invalid_chunk_parameters(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_text_into_chunks("text", chunk_size=chunk_size, overlap=overlap)


def test_extract_text_from_pdf():
    assert "Hello semantic search" in extract_text_from_pdf(make_pdf("Hello semantic search"))


def test_invalid_pdf_raises_document_error():
    with pytest.raises(DocumentError):
        extract_text_from_pdf(b"not a pdf")


def test_pdf_without_text_raises_document_error():
    with pytest.raises(DocumentError):
        extract_text_from_pdf(make_pdf(""))
