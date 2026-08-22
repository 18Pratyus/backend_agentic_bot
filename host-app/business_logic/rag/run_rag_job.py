"""Run one ingestion job end to end: file on disk -> vectors in a namespace.

This is the worker the orchestrator spawns per job. It owns the job for its
whole life: it drives the RAG MCP tools, writes progress to the rag_jobs row as
it goes, and on success registers the user's agent so their questions have
somewhere to go.

WHY THE SEQUENCE IS FIXED, not chosen by a language model.

The three steps have a hard dependency chain — you cannot chunk text you have
not extracted, or store vectors you have not embedded — and every one of them
has an irreversible side effect on a user's private data. A model that skips
chunking silently produces an empty knowledge base; one that invents a
namespace writes a user's documents where another user can find them. So the
model is not in this loop. What the "agent" owns is the job: progress, failure
handling, and reporting — the parts that genuinely need judgement — while the
order of operations is code, because it is not a judgement call.

The MCP tools are still the only way the work is done, and the server still
holds the in-flight scratch (job_state.py) between calls. Both stay true when
the LLM-driven path is added later for the conversational half of setup.
"""

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from business_logic.rag.exceptions import RagJobNotFoundError
from business_logic.rag.rag_agent_registry import register_agent
from business_logic.rag.stage_source import discard_source
from database.models import RagJob, User
from database.timestamps import now_sqlite_format
from mcp_runtime import rag_client
from mcp_runtime.mcp_loop import run_coroutine

log = logging.getLogger(__name__)

# Rough seconds per chunk, used only for the "about N minutes left" estimate the
# UI shows. Measured against gemini-embedding-001 in batches of 100; wrong by a
# factor of two is harmless here, and it beats showing no estimate at all.
_SECONDS_PER_CHUNK = 0.06

# Progress is reported in coarse steps rather than a smooth bar, because the
# work is genuinely lumpy: extraction and chunking are fast, embedding is
# everything. The numbers are chosen so the bar does not sit at 0% or 99%.
_PROGRESS_EXTRACTED = 15
_PROGRESS_CHUNKED = 30
_PROGRESS_STORED = 100

# The MCP call itself is bounded by RAG_TOOL_TIMEOUT_SECONDS; this is the outer
# wait, kept slightly longer so a tool that times out reports its own error
# rather than being cut off by the caller with a less useful one.
_CALL_TIMEOUT_S = 960.0


@dataclass(frozen=True)
class RagJobResult:
    rag_job_id: str
    status: str
    chunk_count: int
    vectors_stored: int
    namespace: str
    error: str | None = None


def run_rag_job(db: Session, rag_job_id: str) -> RagJobResult:
    """Build the knowledge base for one job, updating its row as it goes.

    Never raises for an ordinary failure — a bad PDF, an unreachable provider —
    because there is no caller waiting to catch it: this runs detached from the
    request that created it. Failures are recorded on the job row, which is what
    the UI polls, and returned in the result.
    """
    job = db.get(RagJob, rag_job_id)
    if job is None:
        raise RagJobNotFoundError(f"No RAG job {rag_job_id}")

    log.info("rag job %s starting (%s)", rag_job_id, job.source_filename)
    job.status = "extracting"
    job.started_at = now_sqlite_format()
    job.progress_percent = 0
    db.commit()

    try:
        chunk_count = _extract_and_chunk(db, job)
        vectors = _embed_and_store(db, job, chunk_count)
    except Exception as exc:
        log.exception("rag job %s failed", rag_job_id)
        return _fail(db, job, str(exc))

    username = db.scalar(select(User.username).where(User.user_id == job.user_id)) or "user"
    register_agent(db, job=job, username=username, vectors_added=vectors)

    job.status = "completed"
    job.chunk_count = chunk_count
    job.embedded_count = vectors
    job.progress_percent = _PROGRESS_STORED
    job.completed_at = now_sqlite_format()
    job.estimated_completion_at = None
    db.commit()

    # The staged file has served its purpose: its text is in the chunks and its
    # chunks are in Pinecone. Keeping user documents on disk after that is
    # storage nobody asked for and a copy nobody is tracking.
    discard_source(job.source_ref)

    log.info("rag job %s completed: %d chunks, %d vectors", rag_job_id, chunk_count, vectors)
    return RagJobResult(
        rag_job_id=rag_job_id,
        status="completed",
        chunk_count=chunk_count,
        vectors_stored=vectors,
        namespace=job.pinecone_namespace or "",
    )


def _extract_and_chunk(db: Session, job: RagJob) -> int:
    """Steps 1 and 2, and the progress writes that go with them."""
    _call(
        "extract_document",
        {
            "rag_job_id": job.rag_job_id,
            "file_path": job.source_ref,
            "source_name": job.source_filename or "",
        },
    )
    job.status = "chunking"
    job.progress_percent = _PROGRESS_EXTRACTED
    db.commit()

    _call(
        "chunk_document",
        {
            "rag_job_id": job.rag_job_id,
            "chunk_size": job.chunk_size,
            "chunk_overlap": job.chunk_overlap,
        },
    )

    # Read the count back from the server's own scratch rather than trusting the
    # estimate: the splitter shifts cuts to sentence boundaries, so the real
    # number differs from the arithmetic the user was shown at planning time.
    progress = json.loads(_call("get_job_progress", {"rag_job_id": job.rag_job_id}))
    chunk_count = int(progress.get("chunk_count", 0))
    if chunk_count == 0:
        raise RuntimeError("No chunks were produced — the document appears to be empty.")

    job.status = "embedding"
    job.chunk_count = chunk_count
    job.progress_percent = _PROGRESS_CHUNKED
    job.estimated_completion_at = _estimate_finish(chunk_count)
    db.commit()
    return chunk_count


def _embed_and_store(db: Session, job: RagJob, chunk_count: int) -> int:
    """Step 3 — the slow one. One MCP call covers every batch.

    Progress cannot be reported from inside it, which is why the estimate above
    exists: the bar holds at 30% while the countdown moves.
    """
    started = time.monotonic()
    _call(
        "embed_and_store",
        {"rag_job_id": job.rag_job_id, "namespace": job.pinecone_namespace},
    )

    progress = json.loads(_call("get_job_progress", {"rag_job_id": job.rag_job_id}))
    stored = int(progress.get("stored_vectors", 0))
    if stored == 0:
        raise RuntimeError("No vectors were stored — the knowledge base would be empty.")

    log.info("rag job %s embedded %d/%d chunks in %.1fs",
             job.rag_job_id, stored, chunk_count, time.monotonic() - started)
    return stored


def _call(tool_name: str, arguments: dict) -> str:
    """Invoke one RAG MCP tool and return its text, raising on failure.

    Unlike the browser tools — where a failure is something the agent reads and
    reacts to — a failed step here means the job cannot continue, so it is
    raised and handled once, at the top of run_rag_job.
    """
    client = rag_client.get_client()
    result = run_coroutine(client.call_tool(tool_name, arguments), timeout=_CALL_TIMEOUT_S)

    text = "\n".join(
        block.text for block in (getattr(result, "content", None) or [])
        if getattr(block, "text", None)
    )
    if getattr(result, "is_error", False):
        raise RuntimeError(text or f"{tool_name} failed.")
    return text


def _estimate_finish(chunk_count: int) -> str:
    seconds = max(5, int(chunk_count * _SECONDS_PER_CHUNK))
    finish = datetime.now(timezone.utc) + timedelta(seconds=seconds)
    return finish.strftime("%Y-%m-%d %H:%M:%S")


def _fail(db: Session, job: RagJob, message: str) -> RagJobResult:
    job.status = "failed"
    job.error_message = message[:1000]
    job.completed_at = now_sqlite_format()
    job.estimated_completion_at = None
    db.commit()
    # The source file is KEPT on failure, unlike the success path: it is what a
    # retry would re-read, and asking the user to upload it again because our
    # embedding provider was rate-limited would be our mistake charged to them.
    return RagJobResult(
        rag_job_id=job.rag_job_id,
        status="failed",
        chunk_count=job.chunk_count or 0,
        vectors_stored=0,
        namespace=job.pinecone_namespace or "",
        error=message,
    )
