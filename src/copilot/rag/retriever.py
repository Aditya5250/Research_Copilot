from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.db.models import Document, DocumentChunk
from copilot.rag.embeddings import embed_query


class RetrievedChunk(BaseModel):
    filename: str = Field(..., description="Source PDF filename")
    page_number: int = Field(..., description="1-based page number in the PDF")
    content: str = Field(..., description="Retrieved text chunk")
    similarity: float = Field(..., description="Cosine similarity score (0 to 1)")


async def retrieve_similar_chunks(
    session: AsyncSession,
    query: str,
    top_k: int = 5,
    min_similarity: float = 0.25,
) -> list[RetrievedChunk]:
    """Retrieve the top-k most relevant document chunks using pgvector cosine distance."""
    query_vector = await embed_query(query)
    distance_expr = DocumentChunk.embedding.cosine_distance(query_vector)

    stmt = (
        select(
            Document.filename,
            DocumentChunk.page_number,
            DocumentChunk.content,
            (1.0 - distance_expr).label("similarity"),
        )
        .join(Document, DocumentChunk.document_id == Document.id)
        .order_by(distance_expr)
        .limit(top_k)
    )

    result = await session.execute(stmt)
    rows = result.all()

    chunks: list[RetrievedChunk] = []
    for filename, page_number, content, similarity in rows:
        sim_score = float(similarity)
        if sim_score >= min_similarity:
            chunks.append(
                RetrievedChunk(
                    filename=filename,
                    page_number=page_number,
                    content=content,
                    similarity=round(sim_score, 4),
                )
            )
    return chunks