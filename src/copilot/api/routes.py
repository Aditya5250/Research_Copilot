import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from copilot.api.schemas import (
    ApprovalRequest,
    HealthResponse,
    ResearchRequest,
    RunStatusResponse,
    UploadResponse,
)
from copilot.config import get_settings
from copilot.db.models import ResearchRun
from copilot.db.session import get_db_session
from copilot.graph.checkpointer import get_postgres_checkpointer
from copilot.graph.state import ResearchState
from copilot.graph.workflow import build_hitl_research_graph
from copilot.guardrails.input_filters import (
    InputValidationError,
    validate_plan_items,
    validate_research_input,
)
from copilot.observability.langfuse import build_runnable_config
from copilot.rag.ingest import ingest_pdf

router = APIRouter()
settings = get_settings()


async def get_checkpointer_dep() -> AsyncIterator[Any]:
    """FastAPI dependency yielding an initialized Postgres checkpointer."""
    async with get_postgres_checkpointer() as checkpointer:
        yield checkpointer


def _sse_event(event_type: str, payload: dict[str, Any]) -> dict[str, str]:
    return {"event": event_type, "data": json.dumps(payload)}


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> HealthResponse:
    """System health check endpoint verifying database connectivity."""
    db_status = "connected"
    try:
        await db.execute(text("SELECT 1"))
    except (SQLAlchemyError, OSError) as e:
        db_status = f"unreachable ({e.__class__.__name__})"

    return HealthResponse(
        status="healthy" if db_status == "connected" else "degraded",
        database=db_status,
        environment=settings.app_env,
        version="0.1.0",
    )


@router.post("/documents/upload", response_model=UploadResponse, tags=["RAG"])
async def upload_document(
    db: Annotated[AsyncSession, Depends(get_db_session)],
    file: Annotated[UploadFile, File()],
) -> UploadResponse:
    """Upload and index a PDF document into pgvector."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    try:
        doc = await ingest_pdf(session=db, filename=file.filename, pdf_source=content)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF ingestion failed: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"PDF ingestion failed: {exc}") from exc

    return UploadResponse(
        document_id=doc.id,
        filename=doc.filename,
        total_pages=doc.total_pages,
        message="Document ingested and indexed successfully.",
    )


@router.post("/research/stream", tags=["Research"])
async def stream_research(
    request: ResearchRequest,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    checkpointer: Annotated[Any, Depends(get_checkpointer_dep)],
) -> EventSourceResponse:
    """Start a research run and stream node updates until the HITL approval pause."""
    try:
        clean_topic = validate_research_input(request.topic)
    except InputValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    capped_loops = min(request.max_loops, settings.max_research_loops)

    thread_id = str(uuid.uuid4())
    run_record = ResearchRun(thread_id=thread_id, topic=clean_topic, status="initialized")
    db.add(run_record)
    await db.commit()

    initial_state = ResearchState(
        topic=clean_topic,
        plan=[],
        research_notes=[],
        draft_report="",
        critique_notes="",
        critique_score=0,
        revision_needed=False,
        iteration=0,
        max_iterations=capped_loops,
        enable_web=request.enable_web,
        enable_rag=request.enable_rag,
        status="initialized",
    )

    graph = build_hitl_research_graph(checkpointer=checkpointer)
    config = build_runnable_config(thread_id)

    async def event_generator() -> AsyncGenerator[dict[str, str], None]:
        yield _sse_event("started", {"thread_id": thread_id, "topic": clean_topic})
        try:
            async for chunk in graph.astream(initial_state, config=config, stream_mode="updates"):
                for node_name, node_output in chunk.items():
                    yield _sse_event(
                        "node_update",
                        {"thread_id": thread_id, "node": node_name, "output": node_output},
                    )

            snapshot = await graph.aget_state(config)
            if snapshot.next:
                run_record.status = "awaiting_approval"
                await db.commit()
                yield _sse_event(
                    "paused_for_approval",
                    {
                        "thread_id": thread_id,
                        "next_nodes": list(snapshot.next),
                        "plan": snapshot.values.get("plan", []),
                    },
                )
            else:
                run_record.status = "completed"
                await db.commit()
                yield _sse_event("completed", {"thread_id": thread_id, "state": snapshot.values})
        except Exception as exc:  # noqa: BLE001
            run_record.status = "failed"
            await db.commit()
            yield _sse_event("error", {"thread_id": thread_id, "detail": str(exc)})

    return EventSourceResponse(event_generator())


@router.post("/research/approve", tags=["Research"])
async def approve_and_resume(
    request: ApprovalRequest,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    checkpointer: Annotated[Any, Depends(get_checkpointer_dep)],
) -> EventSourceResponse:
    """Approve or edit the research plan and stream the remaining workflow execution."""


    try:
        clean_plan = validate_plan_items(request.updated_plan)
    except InputValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    graph = build_hitl_research_graph(checkpointer=checkpointer)
    config = build_runnable_config(request.thread_id)

    if clean_plan is not None:
        await graph.aupdate_state(
            config,
            {"plan": clean_plan, "status": "approved"},
        )

    stmt = select(ResearchRun).where(ResearchRun.thread_id == request.thread_id)
    result = await db.execute(stmt)
    run_record = result.scalar_one_or_none()

    async def event_generator() -> AsyncGenerator[dict[str, str], None]:
        yield _sse_event("resumed", {"thread_id": request.thread_id})
        try:
            async for chunk in graph.astream(None, config=config, stream_mode="updates"):
                for node_name, node_output in chunk.items():
                    yield _sse_event(
                        "node_update",
                        {"thread_id": request.thread_id, "node": node_name, "output": node_output},
                    )

            snapshot = await graph.aget_state(config)
            final_values = snapshot.values
            if run_record is not None:
                run_record.status = final_values.get("status", "completed")
                run_record.critique_score = final_values.get("critique_score")
                run_record.final_report = final_values.get("draft_report")
                await db.commit()

            yield _sse_event(
                "completed",
                {"thread_id": request.thread_id, "state": final_values},
            )
        except Exception as exc:  # noqa: BLE001
            if run_record is not None:
                run_record.status = "failed"
                await db.commit()
            yield _sse_event("error", {"thread_id": request.thread_id, "detail": str(exc)})

    return EventSourceResponse(event_generator())


@router.get("/research/{thread_id}", response_model=RunStatusResponse, tags=["Research"])
async def get_run_status(
    thread_id: str,
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> RunStatusResponse:
    """Retrieve stored status and final report for a research thread."""
    stmt = select(ResearchRun).where(ResearchRun.thread_id == thread_id)
    result = await db.execute(stmt)
    run_record = result.scalar_one_or_none()
    if run_record is None:
        raise HTTPException(status_code=404, detail="Research run not found.")

    return RunStatusResponse(
        thread_id=run_record.thread_id,
        topic=run_record.topic,
        status=run_record.status,
        critique_score=run_record.critique_score,
        final_report=run_record.final_report,
    )