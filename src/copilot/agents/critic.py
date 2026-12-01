from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from copilot.agents.base import BaseAgent
from copilot.llm.wrappers import with_structured_output

CRITIC_SYSTEM_PROMPT = """You are a strict Research Quality Reviewer.
Evaluate the draft report against the original topic and collected research notes.
Check for:
1. Completeness: Are all aspects of the topic covered?
2. Grounding & Citations: Are claims backed by inline citations AND does the report end with a `## References` section containing real URLs or document+page citations from the notes?
3. Clarity & Structure: Is the report well-organized and easy to read?

Set `revision_needed` to True if the score is below 8, if inline citations or the `## References` section are missing, or if major gaps/ungrounded claims exist."""


class CritiqueResult(BaseModel):
    score: int = Field(..., ge=1, le=10, description="Overall quality score from 1 to 10")
    revision_needed: bool = Field(
        ..., description="Whether the report requires another research/writing pass"
    )
    critique_notes: str = Field(
        ..., description="Actionable feedback for improving the report"
    )


class CriticAgent(BaseAgent):
    """Agent that evaluates draft reports and decides whether revision is required."""

    name: str = "critic"

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(llm=llm)

    async def run(
        self,
        topic: str,
        draft_report: str,
        research_notes: list[str],
    ) -> CritiqueResult:
        """Review the draft report and emit structured critique feedback."""
        structured_llm = with_structured_output(self.llm, CritiqueResult)
        notes_text = "\n\n---\n\n".join(research_notes)

        messages = [
            SystemMessage(content=CRITIC_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Topic: {topic}\n\n"
                    f"Draft Report:\n{draft_report}\n\n"
                    f"Source Notes:\n{notes_text}"
                )
            ),
        ]
        return await structured_llm.ainvoke(messages)