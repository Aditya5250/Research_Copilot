import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from evals.metrics import EvalCaseResult, evaluate_report

DEFAULT_DATASET = Path(__file__).parent / "datasets" / "golden_qa.json"


def load_dataset(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    """Load golden evaluation cases from JSON."""
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


async def run_offline_benchmark(dataset_path: Path = DEFAULT_DATASET) -> list[EvalCaseResult]:
    """Run deterministic evaluation over reference contexts as a baseline check."""
    cases = load_dataset(dataset_path)
    results: list[EvalCaseResult] = []
    for case in cases:
        synthetic_report = " ".join(case["reference_context"]) + " [1]"
        results.append(
            evaluate_report(
                case_id=case["id"],
                report=synthetic_report,
                expected_facts=case["expected_facts"],
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI Research Copilot evaluations.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()

    results = asyncio.run(run_offline_benchmark(args.dataset))
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(
            f"[{status}] {res.case_id}: "
            f"fact_recall={res.fact_recall:.2f}, citations={res.citation_count}"
        )


if __name__ == "__main__":
    main()