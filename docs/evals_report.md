# AI Research Copilot — Observability & Evaluation Report

## 1. Observability (Langfuse)
Every LangGraph execution is traced via `src/copilot/observability/langfuse.py`:
- **Node-level spans**: Tracks latency for `planner`, `researcher`, `writer`, and `critic`.
- **Token & Cost Tracking**: Captures input/output tokens per agent turn.
- **Thread Correlation**: Links traces directly to PostgreSQL `thread_id` runs.

## 2. Evaluation Suite (`evals/`)
- **Dataset**: `evals/datasets/golden_qa.json`
- **Metrics**:
  - **Fact Recall**: Fraction of expected domain facts present in the final report.
  - **Citation Density**: Count of inline URLs and `[Doc N]` / `[N]` references.
  - **RAGAS Compatibility**: Ready for faithfulness and answer-relevancy scoring with live LLM runs.

## 3. Running Evaluations Locally
```powershell
.\.venv\Scripts\python.exe -m evals.run_evals
```