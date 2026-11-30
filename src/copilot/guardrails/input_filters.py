import re

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system|developer)\s+prompt", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?safety\s+(rules|guidelines)", re.IGNORECASE),
    re.compile(r"\bact\s+as\s+dan\b", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
)


class InputValidationError(ValueError):
    """Raised when user input fails safety or format validation."""


def sanitize_text(text: str) -> str:
    """Normalize whitespace and strip control characters."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return " ".join(cleaned.split())


def validate_research_input(topic: str, max_length: int = 500) -> str:
    """Validate and sanitize a research topic against length and injection rules."""
    cleaned = sanitize_text(topic)
    if len(cleaned) < 3:
        raise InputValidationError("Research topic must be at least 3 characters.")
    if len(cleaned) > max_length:
        raise InputValidationError(f"Research topic exceeds maximum length of {max_length}.")

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            raise InputValidationError(
                "Input rejected by safety filter: potential prompt injection detected."
            )
    return cleaned


def validate_plan_items(plan: list[str] | None) -> list[str] | None:
    """Validate human-edited plan sub-questions before resuming the workflow."""
    if plan is None:
        return None
    validated = [validate_research_input(item, max_length=300) for item in plan if item.strip()]
    if not validated:
        raise InputValidationError("Approved research plan must contain at least one question.")
    return validated