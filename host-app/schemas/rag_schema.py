"""Request and response shapes for the Self-RAG API (point 9)."""

from pydantic import BaseModel, ConfigDict


class PlanRagRequest(BaseModel):
    """Ask what a build would look like, before committing to it."""

    text: str = ""
    source_type: str = "pasted_text"
    chunk_size: int | None = None
    chunk_overlap: int | None = None


class RagPlanOut(BaseModel):
    """The proposal the UI renders: defaults marked Recommended, plus the range
    the user may move within. min/max are sent so the sliders cannot be dragged
    outside what the backend would accept — the same bounds, not a second copy
    maintained in the frontend."""

    char_count: int
    word_count: int
    chunk_size: int
    chunk_size_min: int
    chunk_size_max: int
    chunk_overlap: int
    chunk_overlap_min: int
    chunk_overlap_max: int
    estimated_chunks: int
    plan_name: str
    max_chars: int
    suggested_namespace: str


class RagJobOut(BaseModel):
    """One ingestion job, as the progress card needs it."""

    model_config = ConfigDict(from_attributes=True)

    rag_job_id: str
    status: str | None
    source_type: str | None
    source_filename: str | None
    char_count: int | None
    word_count: int | None
    chunk_size: int | None
    chunk_overlap: int | None
    chunk_count: int | None
    embedded_count: int
    progress_percent: int
    pinecone_namespace: str | None
    estimated_completion_at: str | None
    error_message: str | None
    created_at: str
    completed_at: str | None
    is_active: bool


class RagAgentOut(BaseModel):
    """The user's knowledge base, once they have one."""

    model_config = ConfigDict(from_attributes=True)

    rag_agent_id: str
    agent_name: str
    storage_mode: str
    pinecone_namespace: str
    embedding_model: str
    embedding_dimension: int
    vector_count: int
    created_at: str
    last_used_at: str | None


class RagStatusOut(BaseModel):
    """Everything the Self-RAG panel needs in one call: whether a knowledge base
    exists, what is currently building, and what has been added before."""

    has_knowledge_base: bool
    agent: RagAgentOut | None
    active_job: RagJobOut | None
    jobs: list[RagJobOut]
    suggested_namespace: str


class CreateRagJobResponse(BaseModel):
    rag_job_id: str
    status: str
    estimated_chunks: int
    pinecone_namespace: str
