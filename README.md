# AI Research Copilot

[![CI](https://github.com/Aditya5250/Research_Copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Aditya5250/Research_Copilot/actions/workflows/ci.yml)

A production-grade, stateful **Multi-Agent AI Research Platform** built with **LangGraph**, **PostgreSQL + pgvector**, **FastAPI (SSE)**, **Streamlit**, **Langfuse**, and **GitHub Actions CI/CD**.

## Live Demo
- **Streamlit Web UI**: https://research-copilot-ui-v855.onrender.com
- **FastAPI Swagger Docs**: https://research-copilot-api-66ul.onrender.com/docs
- **Health Check**: https://research-copilot-api-66ul.onrender.com/api/health

## Architecture

```mermaid
flowchart LR
    U[User / Streamlit UI] -->|REST & SSE| API[FastAPI + Guardrails]
    API --> G[LangGraph StateGraph]
    G --> P[Planner Agent]
    P -->|HITL Approval Interrupt| R[Researcher Agent]
    R -->|Web Search| T[Tavily API]
    R -->|Vector RAG| V[(Postgres + pgvector)]
    R --> W[Writer Agent]
    W --> C[Critic Agent]
    C -->|Revision Needed| R
    C -->|Approved| API
    G -.->|Checkpoints| V
    G -.->|Traces & Cost| LF[Langfuse]
```

## Key Features
- **Multi-Agent Orchestration**: `Planner -> Researcher -> Writer -> Critic` cyclical LangGraph workflow with automated quality revision loops.
- **Hybrid RAG**: Combines live web search (Tavily with exponential backoff retries) and semantic vector search over uploaded PDFs (`pgvector`).
- **Human-in-the-Loop (HITL)**: Pauses after planning (`AsyncPostgresSaver` checkpoints) so users can inspect, edit, and approve sub-questions before deep research.
- **Real-Time Streaming**: Server-Sent Events (SSE) stream node updates to the Streamlit UI.
- **Guardrails & Hardening**: Prompt-injection filtering, loop caps, and token budget tracking.
- **Observability & Evals**: Langfuse tracing and automated golden-dataset evaluations (`evals/run_evals.py`).

## Quickstart (Docker Compose)

1. Create your `.env` file from the template:
   ```bash
   cp .env.example .env
   # Add ANTHROPIC_API_KEY / OPENAI_API_KEY and TAVILY_API_KEY
   ```
2. Launch the full stack (`postgres` + `backend` + `frontend`):
   ```bash
   docker compose up --build
   ```
3. Access the services:
   - **Streamlit UI**: http://localhost:8501
   - **FastAPI Docs**: http://localhost:8000/docs

## Local Development (Without Docker for App)
```powershell
docker compose up -d postgres
.\.venv\Scripts\python.exe -m uvicorn copilot.main:app --reload --port 8000
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

## Quality Checks & Evals
```powershell
.\.venv\Scripts\ruff.exe check src tests frontend evals
.\.venv\Scripts\mypy.exe src
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe -m evals.run_evals
```

## Cloud Deployment Guide (Render / Railway + Neon)
1. **Database**: Provision a managed PostgreSQL database with `pgvector` enabled (e.g., [Neon](https://neon.tech) or Supabase) and set `DATABASE_URL` + `CHECKPOINT_DB_URL`.
2. **Backend Service**: Deploy `docker/Dockerfile.backend` on Render or Railway (port `8000`), adding your `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `TAVILY_API_KEY`, `LANGFUSE_*`, and DB URLs as environment variables.
3. **Frontend Service**: Deploy `docker/Dockerfile.frontend` on Render or Railway (port `8501`), setting `API_BASE_URL=https://<your-backend-url>/api`.