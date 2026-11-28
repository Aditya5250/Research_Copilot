from typing import TypedDict


class ResearchState(TypedDict):
    """Shared state passed across all nodes in the LangGraph research workflow."""
    topic: str
    plan: list[str]
    research_notes: list[str]
    draft_report: str
    critique_notes: str
    critique_score: str
    revision_needed: bool
    iteration: int
    max_iterations: int
    enable_web: bool
    enable_rag: bool
    status: str

