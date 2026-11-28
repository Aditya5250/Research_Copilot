from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from copilot.agents.critic import CritiqueResult
from copilot.agents.planner import ResearchPlan
from copilot.agents.researcher import ResearchOutput
from copilot.graph.state import ResearchState
from copilot.graph.workflow import build_research_graph


def _initial_state(max_iterations: int = 3) -> ResearchState:
    return ResearchState(
        topic="Compare EV battery market in India vs China",
        plan=[],
        research_notes=[],
        draft_report="",
        critique_notes="",
        critique_score=0,
        revision_needed=False,
        iteration=0,
        max_iterations=max_iterations,
        enable_web=True,
        enable_rag=False,
        status="initialized",
    )


@pytest.mark.asyncio
async def test_graph_completes_on_first_critic_approval() -> None:
    mock_plan = ResearchPlan(
        sub_questions=["What is India's EV battery capacity?", "What is China's share?"],
        rationale="Covers both markets.",
    )
    mock_research = ResearchOutput(
        query="Compare EV battery market",
        summary="China leads in LFP cells [https://example.com/china].",
        tool_calls_made=1,
    )
    mock_critique = CritiqueResult(
        score=9,
        revision_needed=False,
        critique_notes="Well-sourced and complete.",
    )

    with (
        patch("copilot.graph.workflow.PlannerAgent.run", new=AsyncMock(return_value=mock_plan)),
        patch(
            "copilot.graph.workflow.ResearcherAgent.run",
            new=AsyncMock(return_value=mock_research),
        ),
        patch(
            "copilot.graph.workflow.WriterAgent.run",
            new=AsyncMock(return_value="# Final Report\n\nCited analysis."),
        ),
        patch("copilot.graph.workflow.CriticAgent.run", new=AsyncMock(return_value=mock_critique)),
    ):
        graph = build_research_graph(llm=MagicMock())
        result = await graph.ainvoke(_initial_state())

    assert result["iteration"] == 1
    assert result["critique_score"] == 9
    assert result["revision_needed"] is False
    assert result["status"] == "completed"
    assert "# Final Report" in result["draft_report"]


@pytest.mark.asyncio
async def test_graph_loops_back_when_critic_requests_revision() -> None:
    mock_plan = ResearchPlan(
        sub_questions=["Compare battery supply chains"],
        rationale="Core supply chain question.",
    )
    mock_research = ResearchOutput(
        query="Supply chains",
        summary="Updated supply chain stats [https://example.com/stats].",
        tool_calls_made=1,
    )
    critique_round_1 = CritiqueResult(
        score=5,
        revision_needed=True,
        critique_notes="Missing India PLI scheme details.",
    )
    critique_round_2 = CritiqueResult(
        score=9,
        revision_needed=False,
        critique_notes="Now complete with PLI scheme details.",
    )

    with (
        patch("copilot.graph.workflow.PlannerAgent.run", new=AsyncMock(return_value=mock_plan)),
        patch(
            "copilot.graph.workflow.ResearcherAgent.run",
            new=AsyncMock(return_value=mock_research),
        ),
        patch(
            "copilot.graph.workflow.WriterAgent.run",
            new=AsyncMock(return_value="# Revised Report\n\nIncludes PLI details."),
        ),
        patch(
            "copilot.graph.workflow.CriticAgent.run",
            new=AsyncMock(side_effect=[critique_round_1, critique_round_2]),
        ),
    ):
        graph = build_research_graph(llm=MagicMock())
        result = await graph.ainvoke(_initial_state(max_iterations=3))

    assert result["iteration"] == 2
    assert len(result["research_notes"]) == 2
    assert result["critique_score"] == 9
    assert result["status"] == "completed"