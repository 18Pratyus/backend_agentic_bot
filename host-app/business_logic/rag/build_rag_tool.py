"""What the model is allowed to do with the user's documents, decided in code.

The user's "My documents" switch is a CAPABILITY GATE, not an instruction. Which
tool exists depends on it, and the model gets exactly one of two:

    switch ON    search_knowledge_base       reads their documents
    switch OFF   request_knowledge_base_access   asks permission, reads nothing

That is the whole guardrail, and it is the same one Agent Mode already uses
(agent/nodes.py: "there is nothing to refuse"). A prompt telling a model not to
search is advice it can be argued out of — by a confusing question, by its own
earlier reply, or by a user who wants it to. A tool that was never bound cannot
be called by anything.

The switch being off therefore does NOT mean the assistant goes blank when a
question might be answerable from the documents. It means the only move
available to it is to ask, which is what request_knowledge_base_access does: it
returns a question and no data, ever. Turning the switch on stays a human
action.

Intent is still the model's judgement — nothing here inspects the user's
wording. What is NOT its judgement is whether that judgement gets to touch
private data.
"""

import logging

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from business_logic.rag.rag_agent_registry import get_agent, touch_agent
from mcp_runtime import rag_client
from mcp_runtime.mcp_loop import run_coroutine

log = logging.getLogger(__name__)

SEARCH_TOOL_NAME = "search_knowledge_base"
ACCESS_REQUEST_TOOL_NAME = "request_knowledge_base_access"

_SEARCH_TIMEOUT_S = 120.0


class SearchKnowledgeBaseArgs(BaseModel):
    """Only the question. The namespace is not offered — see module docstring."""

    question: str = Field(
        description=(
            "What to look for, phrased as the user asked it. Their own words "
            "retrieve better than a keyword summary of them."
        )
    )
    top_k: int = Field(
        default=5,
        description=(
            "How many passages to retrieve. 5 suits most questions; raise it "
            "for a broad question that spans several parts of a document."
        ),
    )


class AccessRequestArgs(BaseModel):
    topic: str = Field(
        description=(
            "What you would look for, in a few words — for example 'their age' "
            "or 'the hotel spending limit'. Shown to the user so they know "
            "exactly what you are asking permission to read."
        )
    )


def build_knowledge_base_tool(
    db: Session, user_id: str, *, enabled: bool
) -> StructuredTool | None:
    """The one knowledge-base tool this turn gets, or None if there is no
    knowledge base to have a tool for.

    Returning None rather than a tool that reports emptiness is deliberate: a
    model shown a tool will eventually try it, and a user with no documents
    should never see their assistant announce that it searched nothing.
    """
    agent = get_agent(db, user_id)
    if agent is None:
        return None

    if enabled:
        return _search_tool(db, agent)
    return _access_request_tool()


def _search_tool(db: Session, agent) -> StructuredTool:
    """Bound only when the user has switched their documents ON."""
    namespace = agent.pinecone_namespace

    def _search(question: str, top_k: int = 5) -> str:
        touch_agent(db, agent)
        return _call_search(namespace, question, top_k)

    return StructuredTool.from_function(
        func=_search,
        name=SEARCH_TOOL_NAME,
        description=(
            "Search the user's OWN uploaded documents and return the passages "
            "that relate to a question. Use this whenever the answer might be "
            "in their material rather than in general knowledge. Answer from "
            "what it returns — quote it, say which passage you used, and say "
            "plainly when the passages do not cover the question."
        ),
        args_schema=SearchKnowledgeBaseArgs,
    )


def _access_request_tool() -> StructuredTool:
    """Bound when the switch is OFF. Reads nothing — it only produces a question.

    There is no namespace here and no client call, so no amount of persuasion
    aimed at the model can turn this into a read of the user's documents. The
    worst it can do is ask.
    """

    def _request(topic: str) -> str:
        # Returned TO THE MODEL, which relays it to the user in its own words.
        # Phrased as instructions rather than as the final sentence so the
        # assistant stays conversational instead of reciting a canned line.
        return (
            f"You do not have access to the user's documents right now, so you "
            f"could not look up {topic}. Do NOT answer from guesswork.\n\n"
            "Reply to the user along these lines, in your own words:\n"
            "- Say their question looks like it might be answered by the "
            "documents they uploaded, but you are not sure that is what they meant.\n"
            f"- Ask whether they want you to look for {topic} in those documents. "
            "Explain that you would need them to switch 'My documents' on, next to "
            "the message box, for you to be able to read them.\n"
            "- Offer the alternative: they can simply tell you the answer here "
            "instead, and you will use it for the rest of the conversation.\n\n"
            "Ask, then stop and wait for their reply."
        )

    return StructuredTool.from_function(
        func=_request,
        name=ACCESS_REQUEST_TOOL_NAME,
        description=(
            "Ask the user for permission to look something up in their uploaded "
            "documents. Use this when their question seems like it might be "
            "answered by their own material but you currently have no access to "
            "it. This does NOT read anything — it only asks."
        ),
        args_schema=AccessRequestArgs,
    )


def _call_search(namespace: str, question: str, top_k: int) -> str:
    """Run the MCP tool, returning failures as text for the model to read.

    A failure here is not fatal to the turn: the model can tell the user it
    could not reach their documents, which is far better than the whole message
    erroring out with nothing said.
    """
    try:
        result = run_coroutine(
            rag_client.get_client().call_tool(
                SEARCH_TOOL_NAME,
                {"namespace": namespace, "question": question, "top_k": top_k},
            ),
            timeout=_SEARCH_TIMEOUT_S,
        )
    except Exception as exc:
        log.warning("knowledge-base search failed: %s", exc)
        return f"The knowledge base could not be reached: {exc}"

    text = "\n".join(
        block.text
        for block in (getattr(result, "content", None) or [])
        if getattr(block, "text", None)
    )
    return text or "No passages found."
