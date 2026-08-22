"""Tool: what this job has done so far."""

import json

import job_state


def get_job_progress(rag_job_id: str) -> str:
    """Check where an ingestion job has got to.

    Use this if you lose track of which steps you have already run — after an
    error, or when picking a job back up. It reports the last completed step
    and the counts so far, so you can continue from there instead of starting
    over and storing everything twice.

    Args:
        rag_job_id: The job to report on.

    Returns:
        A JSON object with the current step and counts, or a note that this job
        is unknown to the server.
    """
    state = job_state.get(rag_job_id)
    if state is None:
        return (f"No working state for job {rag_job_id!r} — it was never started "
                "here, or the server restarted. Begin again with extract_document.")
    return json.dumps(state.summary(), indent=2)
