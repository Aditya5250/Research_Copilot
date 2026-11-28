from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from copilot.agents.base import BaseAgent
from copilot.llm.wrappers import with_structured_output

PLANNER_SYSTEM_PROMPT = """You are a Senior Research Strategist.
Given a research topic, break it down into 3 to 5 specific, non-overlapping sub-questions
that will guide thorough investigation across web sources and internal documents.
Return concise, actionable research questions."""


class ResearchPlan(BaseModel):
    sub_questions: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Ordered list of focused research sub-questions",
    )
    rationale: str = Field(
        ...,
        description="Brief explanation of why these sub-questions cover the topic",
    )


class PlannerAgent(BaseAgent):
    """Agent responsible for decomposing a topic into a structured research plan."""

    name: str = "planner"

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(llm=llm)

    async def run(self, topic: str) -> ResearchPlan:
        """Generate a structured research plan for the given topic."""
        structured_llm = with_structured_output(self.llm, ResearchPlan)
        messages = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=f"Create a research plan for:\n\n{topic}"),
        ]
        return await structured_llm.ainvoke(messages)