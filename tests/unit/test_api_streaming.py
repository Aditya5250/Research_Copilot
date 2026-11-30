from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from copilot.agents.critic import CritiqueResult
from copilot.agents.planner import ResearchPlan
from copilot.agents.researcher import ResearchOutput
from copilot.api.routes import get_checkpointer_dep
from copilot.db.session import get_db_session
from copilot.graph.checkpointer import get_memory_checkpointer
from copilot.main import app


@pytest.mark.asyncio
async def test_stream_and_approve_hitl_workflow() -> None:
    memory_saver = get_memory_checkpointer()
    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()

    mock_scalar_result = MagicMock()
    mock_scalar_result.scalar_one_or_none.return_value = None
    mock_db.execute = AsyncMock(return_value=mock_scalar_result)

    async def override_db() -> AsyncGenerator[MagicMock, None]:
        yield mock_db

    async def override_checkpointer() -> AsyncGenerator[object, None]:
        yield memory_saver

    app.dependency_overrides[get_db_session] = override_db
    app.dependency_overrides[get_checkpointer_dep] = override_checkpointer

    mock_plan = ResearchPlan(sub_questions=["Q1", "Q2"], rationale="Test plan.")
    mock_research = ResearchOutput(query="Q1", summary="Mock summary.", tool_calls_made=1)
    mock_critique = CritiqueResult(score=9, revision_needed=False, critique_notes="Great.")

    try:
        with (
            patch(
                "copilot.graph.workflow.PlannerAgent.run",
                new=AsyncMock(return_value=mock_plan),
            ),
            patch(
                "copilot.graph.workflow.ResearcherAgent.run",
                new=AsyncMock(return_value=mock_research),
            ),
            patch(
                "copilot.graph.workflow.WriterAgent.run",
                new=AsyncMock(return_value="# Streamed Report"),
            ),
            patch(
                "copilot.graph.workflow.CriticAgent.run",
                new=AsyncMock(return_value=mock_critique),
            ),
            patch("copilot.api.routes.build_hitl_research_graph") as mock_builder,
        ):
            from copilot.graph.workflow import build_hitl_research_graph as real_builder

            mock_builder.side_effect = lambda checkpointer: real_builder(
                checkpointer=checkpointer,
                llm=MagicMock(),
            )

            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as ac:
                stream_resp = await ac.post(
                    "/api/research/stream",
                    json={"topic": "EV battery market"},
                )
                assert stream_resp.status_code == 200
                assert "paused_for_approval" in stream_resp.text

                # Extract thread_id from SSE stream
                import json

                thread_id = ""
                for line in stream_resp.text.splitlines():
                    if line.startswith("data:") and "paused_for_approval" not in line:
                        parsed = json.loads(line.removeprefix("data:").strip())
                        if "thread_id" in parsed:
                            thread_id = parsed["thread_id"]
                            break

                approve_resp = await ac.post(
                    "/api/research/approve",
                    json={"thread_id": thread_id, "updated_plan": ["Edited Q1"]},
                )
                assert approve_resp.status_code == 200
                assert "# Streamed Report" in approve_resp.text
    finally:
        app.dependency_overrides.clear()