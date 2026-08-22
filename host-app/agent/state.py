from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    """messages is seeded fresh on every invoke from build_context_from_leaf
    (the SQL parent_message_id chain) — the checkpointer persists LangGraph's
    own run state, it is not the source of truth for chat history."""

    messages: Annotated[list, add_messages]
