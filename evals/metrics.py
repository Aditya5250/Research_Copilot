import re

from pydantic import BaseModel, Field


class EvalCaseResult(BaseModel):
    case_id: str
    fact_recall: float = Field(..., ge=0.0, le=1.0)
    has_citations: bool
    citation_count: int = Field(..., ge=0)
    passed: bool


def compute_fact_recall(report: str, expected_facts: list[str]) -> float:
    """Compute fraction of expected key facts/terms present in the report."""
    if not expected_facts:
        return 1.0
    lowered = report.lower()
    matched = sum(1 for fact in expected_facts if fact.lower() in lowered)
    return round(matched / len(expected_facts), 4)


def count_citations(report: str) -> int:
    """Count inline URL or bracketed document/page citations in a Markdown report."""
    url_matches = re.findall(r"https?://[^\s\)\]]+", report)
    doc_matches = re.findall(r"\[(?:Doc\s*\d+|\d+)\]", report)
    return len(url_matches) + len(doc_matches)


def evaluate_report(
    case_id: str,
    report: str,
    expected_facts: list[str],
    min_recall: float = 0.6,
) -> EvalCaseResult:
    """Evaluate a generated research report against expected facts and citation presence."""
    recall = compute_fact_recall(report, expected_facts)
    citations = count_citations(report)
    has_citations = citations > 0
    return EvalCaseResult(
        case_id=case_id,
        fact_recall=recall,
        has_citations=has_citations,
        citation_count=citations,
        passed=(recall >= min_recall and has_citations),
    )