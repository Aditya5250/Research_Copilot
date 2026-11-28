from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from copilot.config import get_settings


def get_embeddings_client() -> OpenAIEmbeddings:
    """Return a configured OpenAIEmbeddings client."""
    settings = get_settings()
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required for generating embeddings.")

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=SecretStr(settings.openai_api_key),
    )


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