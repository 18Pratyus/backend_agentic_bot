"""Working memory for an ingestion job, held between tool calls.

The agent drives ingestion as a sequence of tool calls — extract, then chunk,
then embed — and each step needs what the previous one produced. Passing a
whole document back and forth through the agent's context is not an option: a
50,000-character document would be re-read by the model on every step, costing
more in tokens than the ingestion itself and eventually overflowing the window.

So the payload stays HERE, on the server, keyed by rag_job_id, and the agent
passes only that id around. What the agent gets back is a summary — counts and
a short preview — which is all it needs to decide what to do next.

Scope and lifetime: one process, in memory, no persistence. That is deliberate.
This is scratch state for a job in flight; the durable record is the rag_jobs
row in SQLite and the vectors in Pinecone. If the server restarts mid-job, the
job is restarted from its file, not resumed from here — resuming half-finished
work from volatile memory is how you get knowledge bases that are silently
missing their middle.
"""

import threading
import time
from dataclasses import dataclass, field

from logger import get_logger

log = get_logger("job_state")

# A job's text and chunks are large. Holding many finished jobs would grow the
# process without bound, so the oldest are dropped once this many are tracked.
MAX_TRACKED_JOBS = 32

# Anything untouched for this long belongs to a job that died. Two hours is far
# beyond any real ingestion, so eviction can never hit live work.
STALE_AFTER_S = 2 * 60 * 60


@dataclass
class JobState:
    """Everything one in-flight ingestion has produced so far."""

    rag_job_id: str
    step: str = "created"            # created -> extracted -> chunked -> stored
    source_path: str = ""
    source_name: str = ""
    text: str = ""
    chunks: list[dict] = field(default_factory=list)
    stored_vectors: int = 0
    namespace: str = ""
    error: str = ""
    updated_at: float = field(default_factory=time.monotonic)

    def summary(self) -> dict:
        """The small, model-readable view. Never includes the document text."""
        return {
            "rag_job_id": self.rag_job_id,
            "step": self.step,
            "source_name": self.source_name,
            "char_count": len(self.text),
            "word_count": len(self.text.split()) if self.text else 0,
            "chunk_count": len(self.chunks),
            "stored_vectors": self.stored_vectors,
            "namespace": self.namespace,
            "error": self.error,
        }


_states: dict[str, JobState] = {}
# Tool calls are served by FastMCP workers, so two steps of two different jobs
# can land on different threads at the same time.
_lock = threading.Lock()


def get_or_create(rag_job_id: str) -> JobState:
    with _lock:
        state = _states.get(rag_job_id)
        if state is None:
            _evict_locked()
            state = JobState(rag_job_id=rag_job_id)
            _states[rag_job_id] = state
        state.updated_at = time.monotonic()
        return state


def get(rag_job_id: str) -> JobState | None:
    with _lock:
        state = _states.get(rag_job_id)
        if state is not None:
            state.updated_at = time.monotonic()
        return state


def discard(rag_job_id: str) -> None:
    """Drop a job's working memory once its vectors are safely stored."""
    with _lock:
        _states.pop(rag_job_id, None)


def _evict_locked(*, now: float | None = None) -> None:
    """Drop stale entries, then the oldest if still over the cap.

    Caller must hold _lock.
    """
    now = time.monotonic() if now is None else now

    for job_id in [j for j, s in _states.items() if now - s.updated_at > STALE_AFTER_S]:
        log.info("evicting stale job state %s", job_id)
        _states.pop(job_id, None)

    while len(_states) >= MAX_TRACKED_JOBS:
        oldest = min(_states, key=lambda j: _states[j].updated_at)
        log.info("evicting oldest job state %s (cap %d reached)", oldest, MAX_TRACKED_JOBS)
        _states.pop(oldest, None)
