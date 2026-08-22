"""Find the passages in one user's namespace closest to a question.

The namespace argument is the tenant boundary, and it is not optional. Pinecone
searches the DEFAULT namespace when none is given, so an omitted namespace does
not fail — it quietly searches the wrong place. Everything upstream of here
resolves the namespace from the authenticated user's rag_agents row for exactly
that reason: it is never taken from a model or a request body.
"""

from dataclasses import dataclass

import settings
from embedding.gemini_embedder import embed_query
from logger import get_logger
from vectorstore.pinecone_index import VectorStoreError, get_index

log = get_logger("query")


@dataclass(frozen=True)
class Passage:
    text: str
    score: float
    chunk_index: int
    source: str


def search(namespace: str, question: str, top_k: int | None = None) -> list[Passage]:
    """The `top_k` passages most similar to `question`, best first."""
    if not namespace:
        raise VectorStoreError("A namespace is required — refusing to search globally.")
    if not question.strip():
        return []

    k = min(top_k or settings.DEFAULT_TOP_K, settings.MAX_TOP_K)

    # Embedded as a QUERY, not a document — see embedding/gemini_embedder.py.
    vector = embed_query(question)

    try:
        response = get_index().query(
            vector=vector,
            top_k=k,
            namespace=namespace,
            include_metadata=True,
        )
    except Exception as exc:
        raise VectorStoreError(f"Search failed: {exc}") from exc

    matches = response.get("matches", []) if isinstance(response, dict) else response.matches
    passages = [
        Passage(
            text=(match["metadata"] or {}).get("text", ""),
            score=float(match["score"]),
            chunk_index=int((match["metadata"] or {}).get("chunk_index", -1)),
            source=(match["metadata"] or {}).get("source", ""),
        )
        for match in matches
    ]

    log.info("searched namespace %r: %d matches", namespace, len(passages))
    return passages


def namespace_stats(namespace: str) -> dict:
    """How many vectors a namespace holds. Used to confirm a build landed."""
    try:
        stats = get_index().describe_index_stats()
    except Exception as exc:
        raise VectorStoreError(f"Could not read index stats: {exc}") from exc

    namespaces = stats.get("namespaces", {}) if isinstance(stats, dict) else (stats.namespaces or {})
    entry = namespaces.get(namespace) or {}
    count = entry.get("vector_count", 0) if isinstance(entry, dict) else getattr(entry, "vector_count", 0)
    return {"namespace": namespace, "vector_count": int(count)}
