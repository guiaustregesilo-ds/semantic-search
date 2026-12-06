"""PDF text extraction and chunking."""

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class DocumentError(ValueError):
    """The uploaded document could not be processed."""


def extract_text_from_pdf(data: bytes) -> str:
    """Return the text of every page of a PDF, pages separated by a blank line."""
    try:
        reader = PdfReader(BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as exc:
        raise DocumentError(f"Invalid PDF file: {exc}") from exc

    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if not text:
        raise DocumentError("The PDF has no extractable text (it may be a scanned image).")
    return text


def split_text_into_chunks(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into fixed-size character windows that overlap by `overlap` characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunks.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
    return chunks
