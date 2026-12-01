from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from copilot.config import get_settings


def get_embeddings_client() -> OpenAIEmbeddings:
    """Return a configured OpenAIEmbeddings client (OpenAI or Gemini OpenAI-compatible)."""
    settings = get_settings()
    if settings.openai_api_key:
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=SecretStr(settings.openai_api_key),
        )
    if settings.gemini_api_key:
        return OpenAIEmbeddings(
            model="gemini-embedding-001",
            api_key=SecretStr(settings.gemini_api_key),
            base_url=settings.gemini_base_url,
            dimensions=settings.embedding_dimension,
        )
    raise ValueError("OPENAI_API_KEY or GEMINI_API_KEY is required for generating embeddings.")


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate vector embeddings for a batch of text chunks."""
    if not texts:
        return []
    client = get_embeddings_client()
    return await client.aembed_documents(texts)


async def embed_query(query: str) -> list[float]:
    """Generate a vector embedding for a single search query."""
    client = get_embeddings_client()
    return await client.aembed_query(query)