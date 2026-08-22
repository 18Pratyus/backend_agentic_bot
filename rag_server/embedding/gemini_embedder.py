"""Turn text into vectors with Gemini's embedding model.

Two entry points, and the difference between them is the whole reason this
file has an opinion: `embed_documents` and `embed_query` ask the model for
DIFFERENT vectors from the same words. gemini-embedding-001 takes a task_type,
and passages-to-be-searched and questions-doing-the-searching are embedded into
complementary positions in the space. Using one type for both costs real
retrieval quality, silently — nothing errors, the answers just get worse.

Everything else here is batching and retries. The client is built once and
cached: it holds a connection pool, and rebuilding it per call would open a new
TLS handshake for every batch.
"""

import time
from functools import lru_cache

from google import genai
from google.genai import types

import settings
from logger import get_logger

log = get_logger("embedding")

# Embedding is the slow, rate-limited, paid-for step of ingestion, and a job is
# many batches. A 429 halfway through must not throw away the batches already
# done, so each batch retries on its own with a widening gap.
_MAX_ATTEMPTS = 4
_BACKOFF_BASE_S = 2.0


class EmbeddingError(Exception):
    """The embedding provider could not be reached, or refused the request."""


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    if not settings.GEMINI_API_KEY:
        raise EmbeddingError(
            "GEMINI_API_KEY is not set — embeddings cannot be generated. "
            "Add it to host-app/secret/.env."
        )
    return genai.Client(api_key=settings.GEMINI_API_KEY)


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed passages for storage. Order out matches order in."""
    return _embed(texts, settings.EMBED_TASK_DOCUMENT)


def embed_query(text: str) -> list[float]:
    """Embed one question for searching."""
    return _embed([text], settings.EMBED_TASK_QUERY)[0]


def _embed(texts: list[str], task_type: str) -> list[list[float]]:
    if not texts:
        return []

    vectors: list[list[float]] = []
    for start in range(0, len(texts), settings.EMBED_BATCH_SIZE):
        batch = texts[start:start + settings.EMBED_BATCH_SIZE]
        vectors.extend(_embed_one_batch(batch, task_type))

    # A short result would misalign every chunk with its vector from that point
    # on — each would be stored under a neighbour's text. Louder to fail here.
    if len(vectors) != len(texts):
        raise EmbeddingError(
            f"Embedding returned {len(vectors)} vectors for {len(texts)} inputs."
        )
    return vectors


def _embed_one_batch(batch: list[str], task_type: str) -> list[list[float]]:
    config = types.EmbedContentConfig(
        task_type=task_type,
        # Matryoshka truncation: ask the model for a narrower vector rather than
        # slicing the full one ourselves, which would leave it un-normalised.
        output_dimensionality=settings.EMBEDDING_DIMENSION,
    )

    last_error: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            response = _client().models.embed_content(
                model=settings.EMBEDDING_MODEL, contents=batch, config=config
            )
            return [list(embedding.values) for embedding in response.embeddings]
        except Exception as exc:
            last_error = exc
            if attempt == _MAX_ATTEMPTS:
                break
            delay = _BACKOFF_BASE_S * (2 ** (attempt - 1))
            log.warning("embed batch failed (attempt %d/%d): %s — retrying in %.0fs",
                        attempt, _MAX_ATTEMPTS, exc, delay)
            time.sleep(delay)

    raise EmbeddingError(
        f"Embedding failed after {_MAX_ATTEMPTS} attempts: {last_error}"
    ) from last_error
