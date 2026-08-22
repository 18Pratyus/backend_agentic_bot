"""Read a staged file's size through the RAG server, without pulling it here.

The plan limits are enforced on EXTRACTED text, not on bytes on disk — a 300KB
PDF can be mostly scanned images and yield two thousand characters, while a
300KB .txt is three hundred thousand. So a file has to be read before it can be
accepted or refused.

Reading it through the MCP tool rather than importing the extractor keeps the
boundary that the two-server split exists for: the host-app decides policy, the
RAG server touches documents. It also means the extraction is not wasted — the
server keeps the text in its job scratch under this same job id, so the build
that follows finds it already there.
"""

import json
from dataclasses import dataclass

from mcp_runtime import rag_client
from mcp_runtime.mcp_loop import run_coroutine

# Extraction is CPU-bound parsing, not a network call. Even a large PDF is well
# inside this; a file that isn't is a file we do not want to accept anyway.
_EXTRACT_TIMEOUT_S = 180.0


@dataclass(frozen=True)
class SourceMeasurements:
    char_count: int
    word_count: int


def measure_staged_source(*, rag_job_id: str, file_path: str, source_name: str) -> SourceMeasurements:
    """Extract the file on the RAG server and return how much text it holds.

    Raises RuntimeError carrying the server's own message when the file cannot
    be read — a scanned PDF, an empty file — so the caller can show it to the
    user unchanged. Those messages are written for people, not for logs.
    """
    client = rag_client.get_client()

    extract = run_coroutine(
        client.call_tool(
            "extract_document",
            {"rag_job_id": rag_job_id, "file_path": file_path, "source_name": source_name},
        ),
        timeout=_EXTRACT_TIMEOUT_S,
    )
    _raise_if_error(extract)

    progress = run_coroutine(
        client.call_tool("get_job_progress", {"rag_job_id": rag_job_id}),
        timeout=_EXTRACT_TIMEOUT_S,
    )
    _raise_if_error(progress)

    summary = json.loads(_text_of(progress))
    return SourceMeasurements(
        char_count=int(summary.get("char_count", 0)),
        word_count=int(summary.get("word_count", 0)),
    )


def _text_of(result) -> str:
    return "\n".join(
        block.text for block in (getattr(result, "content", None) or [])
        if getattr(block, "text", None)
    )


def _raise_if_error(result) -> None:
    if getattr(result, "is_error", False):
        raise RuntimeError(_text_of(result) or "The document could not be read.")
