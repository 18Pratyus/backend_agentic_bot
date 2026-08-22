"""Where an ingestion job actually runs, and the seam for changing that.

Embedding a long document takes minutes. That cannot happen inside the request
that submits it — the user would stare at a hanging upload, and any proxy in
front would time out first. So submission returns a job id immediately and the
work goes somewhere else.

TODAY that somewhere is a daemon thread. It is honest about its limits:

    single process   Jobs run on the machine that accepted them. Two app
                     instances do not share a queue.
    not durable      A restart mid-job loses it. The job row is left at its last
                     status, so it shows as stalled rather than silently
                     'completed' — and the staged file is still on disk, so it
                     can be resubmitted.
    unbounded        A burst of uploads becomes a burst of threads.

That is the right trade for the current scale — no Redis to run, no worker to
deploy — but it is NOT where this should stay. The replacement is a real queue
(arq, being asyncio-native and a natural fit for FastAPI; RQ if a sync worker is
preferred), running as a separate process against the same codebase.

The point of this module is that the replacement touches THIS FILE ONLY.
Everything upstream calls submit_job(rag_job_id) and everything downstream is
run_rag_job(db, rag_job_id); neither knows or cares what is in between.
"""

import logging
import threading

from business_logic.rag.run_rag_job import run_rag_job
from database.session import get_session_factory

log = logging.getLogger(__name__)


def submit_job(rag_job_id: str) -> None:
    """Start building this knowledge base, and return immediately."""
    thread = threading.Thread(
        target=_run_detached,
        args=(rag_job_id,),
        name=f"rag-job-{rag_job_id[:8]}",
        # Daemon so a shutdown is not held open by an ingestion in flight. The
        # job is resumable from its staged file; blocking the process from
        # exiting is worse than an interrupted job that reports itself as such.
        daemon=True,
    )
    thread.start()
    log.info("rag job %s dispatched", rag_job_id)


def _run_detached(rag_job_id: str) -> None:
    """Run one job with its OWN database session.

    A request-scoped Session (Depends(get_db)) is closed the moment its response
    is sent, which is long before this finishes — and SQLAlchemy Sessions are
    not thread-safe in any case. This thread therefore opens and owns its own.
    """
    db = get_session_factory()()
    try:
        run_rag_job(db, rag_job_id)
    except Exception:
        # run_rag_job records ordinary failures on the job row itself. Reaching
        # here means something outside that path broke — nothing is waiting on
        # this thread, so log it rather than dying silently.
        log.exception("rag job %s crashed outside its own error handling", rag_job_id)
    finally:
        db.close()
