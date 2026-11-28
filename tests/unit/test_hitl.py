from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.runnables import RunnableConfig

from copilot.agents.critic import CritiqueResult
from copilot.agents.planner import ResearchPlan
from copilot.agents.researcher import ResearchOutput
from copilot.graph.checkpointer import get_memory_checkpointer
from copilot.graph.state import ResearchState
from copilot.graph.workflow import build_hitl_research_graph, resume_research_graph


def _initial_state() -> ResearchState:
    return ResearchState(
        topic="Compare EV battery market in India vs China",
        plan=[],
        research_notes=[],
        draft_report="",
        critique_notes="",
        critique_score=0,
        revision_needed=False,
        iteration=0,
        max_iterations=3,
        enable_web=True,
        enable_rag=False,
        status="initialized",
    )


@pytest.mark.asyncio
async def test_hitl_pauses_after_planner_and_resumes_with_edited_plan() -> None:
    mock_plan = ResearchPlan(
        sub_questions=["Initial question 1", "Initial question 2"],
        rationale="Initial plan.",
    )
    mock_research = ResearchOutput(
        query="Edited plan query",
        summary="Detailed findings on India PLI and China CATL [https://example.com].",
        tool_calls_made=1,
    )
    mock_critique = CritiqueResult(
        score=9,
        revision_needed=False,
        critique_notes="Approved.",
    )

    checkpointer = get_memory_checkpointer()
    thread_id = "test-thread-hitl-1"
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    with (
        patch("copilot.graph.workflow.PlannerAgent.run", new=AsyncMock(return_value=mock_plan)),
        patch(
            "copilot.graph.workflow.ResearcherAgent.run",
            new=AsyncMock(return_value=mock_research),
        ),
        patch(
            "copilot.graph.workflow.WriterAgent.run",
            new=AsyncMock(return_value="# Approved Report\n\nBased on edited plan."),
        ),
        patch("copilot.graph.workflow.CriticAgent.run", new=AsyncMock(return_value=mock_critique)),
    ):
        graph = build_hitl_research_graph(checkpointer=checkpointer, llm=MagicMock())

        # 1. Start execution -> should pause before 'researcher'
        paused_state = await graph.ainvoke(_initial_state(), config=config)
        assert paused_state["status"] == "planned"
        assert paused_state["plan"] == ["Initial question 1", "Initial question 2"]
        assert paused_state["iteration"] == 0

        snapshot = await graph.aget_state(config)
        assert snapshot.next == ("researcher",)

        # 2. Human edits the plan and resumes execution
        edited_plan = ["Compare India ACC PLI vs China LFP dominance"]
        final_state = await resume_research_graph(
            graph=graph,
            thread_id=thread_id,
            updated_plan=edited_plan,
        )

    assert final_state["plan"] == edited_plan
    assert final_state["iteration"] == 1
    assert final_state["status"] == "completed"
    assert "# Approved Report" in final_state["draft_report"]