from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from copilot.config import get_settings


def get_memory_checkpointer() -> InMemorySaver:
    """Return an in-memory checkpointer for unit tests and local dry runs."""
    return InMemorySaver()


@asynccontextmanager
async def get_postgres_checkpointer() -> AsyncIterator[AsyncPostgresSaver]:
    """Yield an initialized AsyncPostgresSaver backed by a psycopg async pool."""
    settings = get_settings()
    async with AsyncConnectionPool(
        conninfo=settings.checkpoint_db_url,
        max_size=10,
        kwargs={"autocommit": True, "row_factory": dict_row},
    ) as pool:
        checkpointer = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
        await checkpointer.setup()
        yield checkpointer