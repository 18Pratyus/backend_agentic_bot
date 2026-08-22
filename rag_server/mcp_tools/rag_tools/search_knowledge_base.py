"""Tool: find the passages that answer a question."""

import job_state
from vectorstore.query_vectors import search


def search_knowledge_base(namespace: str, question: str, top_k: int = 5) -> str:
    """Search the user's own documents for passages relevant to a question.

    Use this whenever the user asks something their uploaded documents might
    answer. Then answer FROM the passages returned — quote and cite them rather
    than filling gaps from general knowledge, and say plainly when the passages
    do not contain the answer.

    Args:
        namespace: The user's namespace, given to you for this conversation.
            Never guess or construct one; it is what keeps their data private.
        question: The user's question, in their own words.
        top_k: How many passages to return. 5 suits most questions; raise it for
            a broad question that spans several parts of a document.

    Returns:
        The matching passages with similarity scores, best first.
    """
    if not namespace:
        return "A namespace is required — refusing to search without one."

    passages = search(namespace, question, top_k=top_k)
    if not passages:
        return ("No passages found. This user's knowledge base is empty, or "
                "nothing in it relates to the question — say so rather than "
                "answering from general knowledge.")

    lines = [f"Found {len(passages)} passage(s), most relevant first:\n"]
    for rank, passage in enumerate(passages, start=1):
        source = passage.source or "uploaded document"
        lines.append(
            f"[{rank}] score {passage.score:.3f} — {source}, chunk {passage.chunk_index}\n"
            f"{passage.text}\n"
        )
    return "\n".join(lines)
