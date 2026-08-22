"""Tool: erase everything stored for one user."""

from vectorstore.upsert_vectors import delete_namespace


def delete_knowledge_base(namespace: str) -> str:
    """Permanently delete every vector in a user's namespace.

    This cannot be undone and the documents would have to be uploaded again.
    Only call it when the user has clearly asked to delete their knowledge
    base — never as a way to clean up before a new upload, which should simply
    add to what is already there.

    Args:
        namespace: The user's namespace.

    Returns:
        Confirmation that the namespace is empty.
    """
    if not namespace:
        return "A namespace is required — refusing to delete without one."

    delete_namespace(namespace)
    return (f"Deleted every vector in namespace {namespace!r}. "
            "This user's knowledge base is now empty.")
