import pytest

from copilot.config import get_settings
from copilot.observability.langfuse import build_runnable_config, get_langfuse_callback
from evals.metrics import compute_fact_recall, count_citations, evaluate_report


def test_langfuse_returns_none_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    get_settings.cache_clear()

    assert get_langfuse_callback() is None
    config = build_runnable_config("thread-123")
    assert config["configurable"]["thread_id"] == "thread-123"
    assert "callbacks" not in config


def test_eval_metrics_score_facts_and_citations() -> None:
    report = (
        "China leads LFP battery manufacturing via CATL [https://example.com/china]. "
        "India is scaling via the PLI scheme [Doc 1]."
    )
    recall = compute_fact_recall(report, ["China", "LFP", "PLI", "MissingTerm"])
    assert recall == 0.75
    assert count_citations(report) == 2

    result = evaluate_report("test-case", report, ["China", "LFP", "PLI"])
    assert result.passed is True
    assert result.has_citations is True