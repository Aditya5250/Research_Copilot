from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from copilot.config import get_settings


def get_embeddings_client() -> Embeddings:
    """Return a configured embeddings client (OpenAI or Gemini)."""
    settings = get_settings()
    if settings.openai_api_key:
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=SecretStr(settings.openai_api_key),
        )
    if settings.gemini_api_key:
        return GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            api_key=SecretStr(settings.gemini_api_key),
        )
    raise ValueError("OPENAI_API_KEY or GEMINI_API_KEY is required for generating embeddings.")


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate vector embeddings for a batch of text chunks."""
    if not texts:
        return []
    settings = get_settings()
    client = get_embeddings_client()
    if isinstance(client, GoogleGenerativeAIEmbeddings):
        return await client.aembed_documents(
            texts,
            output_dimensionality=settings.embedding_dimension,
        )
    return await client.aembed_documents(texts)


async def embed_query(query: str) -> list[float]:
    """Generate a vector embedding for a single search query."""
    settings = get_settings()
    client = get_embeddings_client()
    if isinstance(client, GoogleGenerativeAIEmbeddings):
        return await client.aembed_query(
            query,
            output_dimensionality=settings.embedding_dimension,
        )
    return await client.aembed_query(query)