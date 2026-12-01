from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from copilot.agents.base import BaseAgent
from copilot.llm.wrappers import extract_text_content

WRITER_SYSTEM_PROMPT = """You are an expert Technical & Market Research Writer.
Synthesize the provided research notes into a clear, well-structured Markdown report.
Requirements:
- Use clear headings, bullet points, and comparative tables where helpful.
- Include inline citations throughout the body (e.g., `[1]`, `[2]` or `[Source](URL)` / `[filename.pdf, Page X]`).
- ALWAYS end the report with a `## References` section listing every cited URL as a clickable Markdown link and/or every cited PDF document with its page number.
- Do NOT invent facts, URLs, or citations that are not present in the research notes.
- If critic feedback is provided, directly address every point raised."""


class WriterAgent(BaseAgent):
    """Agent responsible for drafting and revising the cited research report."""

    name: str = "writer"

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(llm=llm)

    async def run(
        self,
        topic: str,
        plan: list[str],
        research_notes: list[str],
        critique_notes: str = "",
    ) -> str:
        """Write or revise a Markdown research report from collected evidence."""
        plan_text = "\n".join(f"- {q}" for q in plan)
        notes_text = "\n\n---\n\n".join(research_notes)

        user_prompt = (
            f"Topic: {topic}\n\n"
            f"Research Plan:\n{plan_text}\n\n"
            f"Collected Research Notes:\n{notes_text}"
        )

        if critique_notes:
            user_prompt += f"\n\nCritic Feedback to Address:\n{critique_notes}"

        messages = [
            SystemMessage(content=WRITER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        response = await self.llm.ainvoke(messages)
        return extract_text_content(response.content)