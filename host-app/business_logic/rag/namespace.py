"""Naming a user's namespace — the boundary their data lives inside.

Two rules pull against each other here. The user gets to name their knowledge
base, because they asked to and because "e7f3a91c-..." is not a name anyone
wants. But the namespace is also the ONLY thing separating one user's private
documents from another's, so it cannot be whatever string arrives in a request.

The reconciliation: the user chooses the label, and this module decides what
that label may contain, then the database's unique index on
(pinecone_index, pinecone_namespace) decides whether they may have it. Two users
who both want "research" do not silently share a namespace — the second is told
to pick another.

Default is "<username>_namespace", which is what the user sees pre-filled.
Note that the DEFAULT is derived from the username while OWNERSHIP is always
recorded by user_id: a username can be changed later, and a namespace must not
move when it is.
"""

import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import RagAgent

MAX_NAMESPACE_LENGTH = 48
MIN_NAMESPACE_LENGTH = 3

# Lowercase letters, digits, underscore and hyphen. Deliberately narrow: this
# string is sent to Pinecone as a path-ish identifier, and anything exotic in it
# is a class of bug nobody wants to debug at query time.
_ALLOWED = re.compile(r"[^a-z0-9_-]+")
_SUFFIX = "_namespace"


class InvalidNamespaceError(Exception):
    """The requested namespace is unusable, or already taken."""


def slugify_namespace(raw: str) -> str:
    """Reduce a user's chosen label to a safe namespace string."""
    cleaned = _ALLOWED.sub("_", (raw or "").strip().lower()).strip("_-")
    # Collapse runs, so "my   notes!!!" doesn't become "my___notes___".
    cleaned = re.sub(r"_{2,}", "_", cleaned)
    return cleaned[:MAX_NAMESPACE_LENGTH]


def default_namespace(username: str) -> str:
    """What the UI pre-fills. Derived from the username; the user may change it."""
    base = slugify_namespace(username) or "user"
    return slugify_namespace(f"{base}{_SUFFIX}")


def validate_namespace(db: Session, namespace: str, *, user_id: str) -> str:
    """Return the namespace to use, or explain why this one cannot be.

    Taken-ness is checked against OTHER users only: a user asking for the
    namespace they already own is re-using their own knowledge base, which is
    the normal case for a second upload, not a conflict.
    """
    cleaned = slugify_namespace(namespace)

    if len(cleaned) < MIN_NAMESPACE_LENGTH:
        raise InvalidNamespaceError(
            f"Name it with at least {MIN_NAMESPACE_LENGTH} letters or numbers."
        )

    owner = db.scalar(
        select(RagAgent.user_id).where(RagAgent.pinecone_namespace == cleaned)
    )
    if owner is not None and owner != user_id:
        raise InvalidNamespaceError(
            f"The name {cleaned!r} is already taken. Try another."
        )

    return cleaned
