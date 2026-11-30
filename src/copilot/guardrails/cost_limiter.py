from copilot.config import get_settings


class TokenBudgetExceededError(RuntimeError):
    """Raised when a research run exceeds its allocated token budget."""


class TokenBudgetTracker:
    """Tracks token consumption for a single research execution."""

    def __init__(self, max_tokens: int | None = None) -> None:
        settings = get_settings()
        self.max_tokens = max_tokens if max_tokens is not None else settings.max_token_budget
        self.tokens_used = 0

    def record_usage(self, tokens: int) -> None:
        """Add tokens consumed by an LLM call and enforce the budget ceiling."""
        if tokens < 0:
            raise ValueError("Token count cannot be negative.")
        self.tokens_used += tokens
        if self.tokens_used > self.max_tokens:
            raise TokenBudgetExceededError(
                f"Token budget exceeded ({self.tokens_used} > {self.max_tokens})."
            )

    @property
    def remaining_tokens(self) -> int:
        """Return remaining token allowance."""
        return max(0, self.max_tokens - self.tokens_used)