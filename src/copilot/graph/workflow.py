from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph

from copilot.agents.critic import CriticAgent
from copilot.agents.planner import PlannerAgent
from copilot.agents.researcher import ResearcherAgent
from copilot.agents.writer import WriterAgent
from copilot.graph.state import ResearchState
from copilot.llm.factory import get_llm
from copilot.tools.rag_search import rag_search_tool
from copilot.tools.web_search import web_search_tool


def should_continue_research(state: ResearchState) -> str:
    """Route back to researcher for revision or finish the workflow."""
    if state["revision_needed"] and state["iteration"] < state["max_iterations"]:
        return "researcher"
    return str(END)


def build_research_graph(
    llm: BaseChatModel | None = None,
    checkpointer: Any = None,
    interrupt_before: list[str] | None = None,
) -> Any:
    """Build and compile the multi-agent LangGraph research workflow."""
    model = llm or get_llm()

    planner = PlannerAgent(llm=model)
    writer = WriterAgent(llm=model)
    critic = CriticAgent(llm=model)

    async def planner_node(state: ResearchState) -> dict[str, Any]:
        plan_result = await planner.run(state["topic"])
        return {
            "plan": plan_result.sub_questions,
            "status": "planned",
        }

    async def researcher_node(state: ResearchState) -> dict[str, Any]:
        tools: list[BaseTool] = []
        if state.get("enable_web", True):
            tools.append(web_search_tool)
        if state.get("enable_rag", True):
            tools.append(rag_search_tool)

        researcher = ResearcherAgent(llm=model, tools=tools)
        plan_bullets = "\n".join(f"- {q}" for q in state["plan"])
        query = f"Topic: {state['topic']}\n\nSub-questions to investigate:\n{plan_bullets}"

        if state.get("critique_notes"):
            query += f"\n\nAddress this critic feedback:\n{state['critique_notes']}"

        output = await researcher.run(query)
        updated_notes = [*state.get("research_notes", []), output.summary]
        return {
            "research_notes": updated_notes,
            "iteration": state.get("iteration", 0) + 1,
            "status": "researched",
        }

    async def writer_node(state: ResearchState) -> dict[str, Any]:
        draft = await writer.run(
            topic=state["topic"],
            plan=state["plan"],
            research_notes=state["research_notes"],
            critique_notes=state.get("critique_notes", ""),
        )
        return {
            "draft_report": draft,
            "status": "drafted",
        }

    async def critic_node(state: ResearchState) -> dict[str, Any]:
        critique = await critic.run(
            topic=state["topic"],
            draft_report=state["draft_report"],
            research_notes=state["research_notes"],
        )
        return {
            "critique_score": critique.score,
            "revision_needed": critique.revision_needed,
            "critique_notes": critique.critique_notes,
            "status": "completed" if not critique.revision_needed else "needs_revision",
        }

    # pyrefly: ignore[bad-specialization]
    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges(
        "critic",
        should_continue_research,
        {
            "researcher": "researcher",
            END: END,
        },
    )

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before,
    )

def build_hitl_research_graph(
    checkpointer: Any,
    llm: BaseChatModel | None = None,
) -> Any:
    """Build the research graph configured to pause before research for human approval."""
    return build_research_graph(
        llm=llm,
        checkpointer=checkpointer,
        interrupt_before=["researcher"],
    )


async def resume_research_graph(
    graph: Any,
    thread_id: str,
    updated_plan: list[str] | None = None,
) -> dict[str, Any]:
    """Optionally update the planned sub-questions and resume an interrupted graph run."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    if updated_plan is not None:
        await graph.aupdate_state(
            config,
            {"plan": updated_plan, "status": "approved"},
        )

    result: dict[str, Any] = await graph.ainvoke(None, config=config)
    return result