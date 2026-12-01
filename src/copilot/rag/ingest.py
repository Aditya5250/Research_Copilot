from io import BytesIO
from pathlib import Path

from pydantic import BaseModel, Field
from pypdf import PdfReader
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.db.models import Document, DocumentChunk
from copilot.rag.embeddings import embed_texts


class TextChunk(BaseModel):
    chunk_index: int = Field(..., description="Sequential chunk index")
    page_number: int = Field(..., description="1-based source PDF page number")
    content: str = Field(..., description="Chunk text content")


def split_text_with_overlap(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping character chunks at word boundaries when possible."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(cleaned):
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def extract_pdf_chunks(
    pdf_source: Path | bytes,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> tuple[int, list[TextChunk]]:
    """Extract and chunk text from a PDF file path or raw bytes."""
    reader = (
        PdfReader(BytesIO(pdf_source))
        if isinstance(pdf_source, bytes)
        else PdfReader(str(pdf_source))
    )

    chunks: list[TextChunk] = []
    chunk_idx = 0

    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for piece in split_text_with_overlap(page_text, chunk_size, chunk_overlap):
            chunks.append(
                TextChunk(
                    chunk_index=chunk_idx,
                    page_number=page_num,
                    content=piece,
                )
            )
            chunk_idx += 1

    return len(reader.pages), chunks


async def ingest_pdf(
    session: AsyncSession,
    filename: str,
    pdf_source: Path | bytes,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    batch_size: int = 50,
) -> Document:
    """Parse, embed, and store a PDF document and its chunks in Postgres in batches."""
    total_pages, text_chunks = extract_pdf_chunks(
        pdf_source=pdf_source,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not text_chunks:
        raise ValueError(f"No extractable text found in PDF: {filename}")

    doc = Document(filename=filename, total_pages=total_pages)
    session.add(doc)
    await session.flush()

    for start in range(0, len(text_chunks), batch_size):
        batch = text_chunks[start : start + batch_size]
        vectors = await embed_texts([c.content for c in batch])
        session.add_all(
            [
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    content=chunk.content,
                    embedding=vector,
                )
                for chunk, vector in zip(batch, vectors, strict=True)
            ]
        )
        await session.flush()

    await session.commit()
    await session.refresh(doc)
    return doc