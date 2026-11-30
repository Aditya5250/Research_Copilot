from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(default="healthy", description="Application operational status")
    database: str = Field(default="unknown", description="Database connection health")
    environment: str = Field(default="development", description="Current runtime environment")
    version: str = Field(default="0.1.0", description="API version")


class UploadResponse(BaseModel):
    document_id: int = Field(..., description="Database ID of the ingested document")
    filename: str = Field(..., description="Uploaded PDF filename")
    total_pages: int = Field(..., description="Number of pages processed")
    message: str = Field(..., description="Status message")


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500, description="Research query or topic")
    max_loops: int = Field(default=3, ge=1, le=5, description="Maximum critic review iterations")
    enable_web: bool = Field(default=True, description="Enable Tavily web search")
    enable_rag: bool = Field(default=True, description="Enable local vector document search")


class ApprovalRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, description="LangGraph thread identifier")
    updated_plan: list[str] | None = Field(
        default=None,
        description="Optional human-edited list of research sub-questions",
    )


class RunStatusResponse(BaseModel):
    thread_id: str
    topic: str
    status: str
    critique_score: int | None = None
    final_report: str | None = None