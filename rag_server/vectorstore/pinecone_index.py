"""The one Pinecone index every user's knowledge base lives inside.

The multi-tenancy decision, stated once here because everything downstream
assumes it: ONE index for the whole platform, ONE namespace per user. Not an
index per user. Namespaces are Pinecone's built-in tenant boundary — a query
scoped to a namespace cannot see another's vectors — while indexes are the unit
of cost and quota. An index per user would multiply both and isolate nothing
further.

The index is created from code, not from the dashboard, and only if missing.
Doing it by hand invites the one mistake that cannot be corrected later: an
index's dimension is fixed at creation, so a dashboard-made index with the
wrong width rejects every vector this platform produces. Creating it here ties
it to EMBEDDING_DIMENSION by construction.
"""

import time
from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec

import settings
from logger import get_logger

log = get_logger("pinecone")


class VectorStoreError(Exception):
    """Pinecone could not be reached, or refused the operation."""


@lru_cache(maxsize=1)
def _pinecone() -> Pinecone:
    if not settings.PINECONE_API_KEY:
        raise VectorStoreError(
            "PINECONE_API_KEY is not set — vectors cannot be stored. "
            "Add it to host-app/secret/.env."
        )
    return Pinecone(api_key=settings.PINECONE_API_KEY)


@lru_cache(maxsize=1)
def get_index():
    """The index handle, creating the index on first use if it doesn't exist.

    Cached: after the first call this is a local object, so the existence check
    costs one network round-trip per process rather than one per tool call.
    """
    client = _pinecone()
    name = settings.PINECONE_INDEX_NAME

    try:
        exists = client.has_index(name)
    except Exception as exc:
        raise VectorStoreError(f"Could not reach Pinecone: {exc}") from exc

    if not exists:
        log.info("creating index %r (dim=%d, metric=%s)",
                 name, settings.EMBEDDING_DIMENSION, settings.PINECONE_METRIC)
        try:
            client.create_index(
                name=name,
                dimension=settings.EMBEDDING_DIMENSION,
                metric=settings.PINECONE_METRIC,
                spec=ServerlessSpec(
                    cloud=settings.PINECONE_CLOUD, region=settings.PINECONE_REGION
                ),
            )
        except Exception as exc:
            # Two jobs starting together can both see "missing" and both try to
            # create. The loser gets an already-exists error, which is a success
            # for our purposes — the index it wanted now exists.
            if "already exists" not in str(exc).lower():
                raise VectorStoreError(f"Could not create index {name!r}: {exc}") from exc
        _wait_until_ready(client, name)

    _assert_dimension_matches(client, name)
    return client.Index(name)


def _wait_until_ready(client: Pinecone, name: str) -> None:
    """Block until a freshly created index accepts writes.

    Serverless index creation returns before the index is usable. Upserting into
    one that is still initialising fails in a way that looks like a bad request,
    so the first ingestion after a cold start would fail for no visible reason.
    """
    deadline = time.monotonic() + settings.INDEX_READY_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            if client.describe_index(name).status.get("ready"):
                log.info("index %r is ready", name)
                return
        except Exception as exc:
            log.warning("waiting for index %r: %s", name, exc)
        time.sleep(settings.INDEX_READY_POLL_S)

    raise VectorStoreError(
        f"Index {name!r} was not ready within {settings.INDEX_READY_TIMEOUT_S}s."
    )


def _assert_dimension_matches(client: Pinecone, name: str) -> None:
    """Refuse to use an index whose width disagrees with the embedding model.

    This catches the one configuration error that produces the most confusing
    symptom: an index created earlier at a different dimension (or by hand)
    rejects every upsert with an error about vector shape, far from the setting
    that actually caused it.
    """
    try:
        actual = client.describe_index(name).dimension
    except Exception as exc:
        raise VectorStoreError(f"Could not describe index {name!r}: {exc}") from exc

    if actual != settings.EMBEDDING_DIMENSION:
        raise VectorStoreError(
            f"Index {name!r} has dimension {actual}, but {settings.EMBEDDING_MODEL} "
            f"is configured to produce {settings.EMBEDDING_DIMENSION}. An index's "
            f"dimension cannot be changed — either set RAG_EMBEDDING_DIMENSION to "
            f"{actual}, or point PINECONE_INDEX_NAME at a new index."
        )
