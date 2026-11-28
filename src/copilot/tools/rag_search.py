from langchain_core.tools import tool
from sqlalchemy.exc import SQLAlchemyError

from copilot.db.session import async_session_maker
from copilot.rag.retriever import retrieve_similar_chunks


@tool("rag_search")
async def rag_search_tool(query: str, top_k: int = 5) -> str:
    """Search uploaded PDF documents in the local knowledge base and return cited excerpts."""
    try:
        async with async_session_maker() as session:
            chunks = await retrieve_similar_chunks(session=session, query=query, top_k=top_k)
    except (ValueError, SQLAlchemyError, OSError) as exc:
        return f"RAG search failed: {exc}"

    if not chunks:
        return f"No relevant excerpts found in uploaded documents for query: {query}"

    formatted = []
    for idx, chunk in enumerate(chunks, start=1):
        formatted.append(
            f"[Doc {idx}] {chunk.filename} (Page {chunk.page_number}, "
            f"Score: {chunk.similarity})\nExcerpt: {chunk.content}"
        )
    return "\n\n".join(formatted)