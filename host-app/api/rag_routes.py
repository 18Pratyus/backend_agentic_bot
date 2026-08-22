"""Self-RAG: build a private knowledge base from the user's own documents,
then answer from it (point 9).

The setup flow is deliberately two requests, not one:

    POST /rag/plan   measure the source and propose settings  (nothing created)
    POST /rag/jobs   the user accepted or adjusted them       (build starts)

That is what makes the panel interactive rather than a form — the user sees how
their document will be cut up, and can move the sliders, before anything is
stored or any embedding is paid for.

Every route is scoped to the authenticated user. The namespace a job writes to
and a question searches is resolved from their own rows, never from the request
body — it is the only thing separating one user's documents from another's.
"""

import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from business_logic.rag import job_runner
from business_logic.rag.create_rag_job import create_rag_job
from business_logic.rag.get_rag_job import get_rag_job, is_active, list_rag_jobs
from business_logic.rag.namespace import default_namespace
from business_logic.rag.measure_source import measure_staged_source
from business_logic.rag.plan_rag_setup import plan_for_text, plan_rag_setup
from business_logic.rag.rag_agent_registry import get_agent
from business_logic.rag.source_limits import (
    SOURCE_FILE_UPLOAD,
    SOURCE_PASTED_TEXT,
    STORAGE_PLATFORM,
)
from business_logic.rag.stage_source import (
    discard_source,
    stage_pasted_text,
    stage_uploaded_file,
)
from core.auth_dependency import get_current_user
from core.jwt_verify import AccessTokenClaims
from database.models import RagJob, User
from database.session import get_db
from schemas.rag_schema import (
    CreateRagJobResponse,
    PlanRagRequest,
    RagAgentOut,
    RagJobOut,
    RagPlanOut,
    RagStatusOut,
)

router = APIRouter(prefix="/rag", tags=["rag"])


# --------------------------------------------------------------------------
# Setup: plan, then build
# --------------------------------------------------------------------------


@router.post("/plan", response_model=RagPlanOut)
def plan_build(
    body: PlanRagRequest,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    """What this text would produce, and how far the user may tune it.

    Free and repeatable — nothing is created, so the panel can call it again on
    every keystroke of the sliders.
    """
    plan = plan_for_text(
        body.text,
        source_type=body.source_type,
        requested_chunk_size=body.chunk_size,
        requested_chunk_overlap=body.chunk_overlap,
    )
    return RagPlanOut(
        **plan.__dict__,
        suggested_namespace=_suggested_namespace(db, user.user_id),
    )


@router.post("/jobs", response_model=CreateRagJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def start_build(
    namespace: str = Form(...),
    source_type: str = Form(...),
    conversation_id: str | None = Form(default=None),
    pasted_text: str = Form(default=""),
    chunk_size: int | None = Form(default=None),
    chunk_overlap: int | None = Form(default=None),
    storage_mode: str = Form(default=STORAGE_PLATFORM),
    file: UploadFile | None = File(default=None),
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    """Accept an approved build and start it in the background.

    202, not 201: the job is accepted, not finished. The response carries the id
    the client polls, and the actual building happens on a worker — embedding a
    long document takes minutes, which is far past what a request should hold.

    multipart rather than JSON because this same endpoint takes a file. Sending
    pasted text through it too keeps ONE creation path — a second JSON endpoint
    would be a second place for the limits and clamping to drift.
    """
    # Generated before staging, because it names the staged file — and before
    # measuring, so the extraction done for validation is stored under the same
    # id the build will use.
    rag_job_id = str(uuid.uuid4())

    if source_type == SOURCE_FILE_UPLOAD:
        if file is None:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "No file was uploaded.")
        content = await file.read()
        path = stage_uploaded_file(
            user_id=user.user_id,
            rag_job_id=rag_job_id,
            filename=file.filename or "upload",
            content=content,
        )
        display_name = file.filename or "upload"
    elif source_type == SOURCE_PASTED_TEXT:
        path = stage_pasted_text(
            user_id=user.user_id, rag_job_id=rag_job_id, text=pasted_text
        )
        display_name = "Pasted text"
    else:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown source type {source_type!r}.")

    # The plan limits are enforced against EXTRACTED text, which for a PDF is
    # only known after reading it. Measuring happens through the RAG server —
    # which keeps the text in its scratch under this job id, so the build that
    # follows finds it already extracted. On any failure the staged file is
    # removed: an over-limit or unreadable document must not leave litter on
    # disk, and no job row exists yet to point at it.
    try:
        measured = measure_staged_source(
            rag_job_id=rag_job_id, file_path=str(path), source_name=display_name
        )
        plan = plan_rag_setup(
            char_count=measured.char_count,
            word_count=measured.word_count,
            source_type=source_type,
            requested_chunk_size=chunk_size,
            requested_chunk_overlap=chunk_overlap,
        )
    except Exception:
        discard_source(path)
        raise

    created = create_rag_job(
        db,
        rag_job_id=rag_job_id,
        user_id=user.user_id,
        conversation_id=conversation_id,
        namespace=namespace,
        source_type=source_type,
        source_path=path,
        source_filename=display_name,
        char_count=measured.char_count,
        word_count=measured.word_count,
        chunk_size=plan.chunk_size,
        chunk_overlap=plan.chunk_overlap,
        storage_mode=storage_mode,
    )

    job_runner.submit_job(created.job.rag_job_id)

    return CreateRagJobResponse(
        rag_job_id=created.job.rag_job_id,
        status=created.job.status or "pending",
        estimated_chunks=created.estimated_chunks,
        pinecone_namespace=created.job.pinecone_namespace or "",
    )


# --------------------------------------------------------------------------
# Progress and state
# --------------------------------------------------------------------------


@router.get("/status", response_model=RagStatusOut)
def get_status(
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    """Everything the Self-RAG panel needs, in one call.

    One endpoint rather than three, because the panel always needs all of it at
    once and three round-trips would let it render in inconsistent states — a
    knowledge base that exists next to a job list that doesn't know about it.
    """
    agent = get_agent(db, user.user_id)
    jobs = [_to_job_out(job) for job in list_rag_jobs(db, user.user_id)]

    return RagStatusOut(
        has_knowledge_base=agent is not None,
        agent=RagAgentOut.model_validate(agent) if agent else None,
        active_job=next((job for job in jobs if job.is_active), None),
        jobs=jobs,
        suggested_namespace=(
            agent.pinecone_namespace if agent else _suggested_namespace(db, user.user_id)
        ),
    )


@router.get("/jobs/{rag_job_id}", response_model=RagJobOut)
def get_job(
    rag_job_id: str,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    """One job's progress. Polled by the UI while the job is active."""
    return _to_job_out(get_rag_job(db, rag_job_id, user.user_id))


# There is no /rag/query endpoint, deliberately. Asking a question is just
# chatting: the model is given the knowledge-base tool and decides for itself
# whether a question calls for the user's documents (see
# business_logic/rag/build_rag_tool.py). A second endpoint that searched
# unconditionally would be a second answer path to keep correct, and would put
# the "is this about their documents?" decision back on the caller — which is
# the thing this design exists to avoid.


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _to_job_out(job: RagJob) -> RagJobOut:
    """Serialise a job row, adding the one field the row does not carry.

    is_active is derived (see get_rag_job.ACTIVE_STATUSES) rather than stored,
    so the set of "still working" statuses is defined once and the frontend
    never has to re-list them. Fields are read off the schema so adding one to
    RagJobOut only needs the column to exist.
    """
    columns = {
        name: getattr(job, name)
        for name in RagJobOut.model_fields
        if name != "is_active"
    }
    return RagJobOut(**columns, is_active=is_active(job))


def _suggested_namespace(db: Session, user_id: str) -> str:
    """What to pre-fill the namespace box with: the user's existing one if they
    have a knowledge base already, otherwise one derived from their username."""
    agent = get_agent(db, user_id)
    if agent is not None:
        return agent.pinecone_namespace

    username = db.scalar(select(User.username).where(User.user_id == user_id)) or "user"
    return default_namespace(username)
