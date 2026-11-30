import os
from typing import Any

from langchain_core.runnables import RunnableConfig
from langfuse.langchain import CallbackHandler

from copilot.config import get_settings


def get_langfuse_callback() -> CallbackHandler | None:
    """Return a configured Langfuse CallbackHandler if credentials are present."""
    settings = get_settings()
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None

    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)

    return CallbackHandler(public_key=settings.langfuse_public_key)


def build_runnable_config(thread_id: str) -> RunnableConfig:
    """Build a LangGraph RunnableConfig with thread_id and optional Langfuse tracing."""
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    handler = get_langfuse_callback()
    if handler is not None:
        config["callbacks"] = [handler]
    return config  # type: ignore[return-value]