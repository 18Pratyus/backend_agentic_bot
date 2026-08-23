"""Errors the RAG flow raises, mapped to HTTP status in core/exception_handlers.py.

Each exists because it needs a DIFFERENT answer from the UI, not just a
different message: too-large input asks the user to trim or upgrade, a bad file
type asks for a different file, a missing knowledge base asks them to build one
first. Collapsing these into ValueError would leave the frontend parsing strings
to tell them apart.
"""


class RagSourceTooLargeError(Exception):
    """The document exceeds the character cap for this user's plan."""


class RagSourceTooSmallError(Exception):
    """Too little text to retrieve against — see source_limits.MIN_PASTED_CHARS."""


class RagSourceTypeError(Exception):
    """Not a PDF or plain-text file, or the file could not be read."""


class RagJobNotFoundError(Exception):
    """No such job, or it belongs to another user."""


class RagAgentNotFoundError(Exception):
    """This user has no knowledge base yet — nothing to search."""


class RagStorageModeUnavailableError(Exception):
    """A storage mode that is declared but not yet switched on (own_infra)."""
