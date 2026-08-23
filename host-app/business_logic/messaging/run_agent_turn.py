"""Runs one agent turn: builds context up to leaf_message_id, invokes the
user's currently-selected LLM provider through the LangGraph agent, and
appends the reply as a new child message.

Shared by send_message (point 3) and the edit/regenerate flow (point 6,
time_travel) so the actual LLM-invocation path exists exactly once.

This is also where the user's knowledge base is attached (point 9) — as a tool
the model may call, not as a branch taken before the model is asked. Nothing
here inspects the user's wording to guess what they meant.
"""

import uuid
from dataclasses import dataclass

from langchain_core.messages import RemoveMessage, SystemMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from sqlalchemy.orm import Session

from agent.checkpointer import get_checkpointer
from agent.graph import build_chat_graph
from business_logic.mcp.build_langchain_tools import build_langchain_tools
from business_logic.mcp.extract_screenshot import strip_markers
from business_logic.messaging.build_context_from_leaf import (
    build_context_from_leaf,
    recompute_context_token_count,
)
from business_logic.preferences.get_llm_provider import get_llm_provider
from business_logic.rag.build_rag_tool import (
    ACCESS_REQUEST_TOOL_NAME,
    SEARCH_TOOL_NAME,
    build_knowledge_base_tool,
)
from database.models import Conversation, Message
from database.timestamps import now_sqlite_format
from llm.count_tokens import count_tokens
from llm.errors import LlmProviderError
from llm.message_text import message_text
from llm.prompts import knowledge_base_prompt, system_prompt as build_system_prompt
from llm.provider_registry import get_chat_model


@dataclass(frozen=True)
class AgentTurnResult:
    message: Message
    # True when the model actually searched the user's documents this turn.
    used_knowledge_base: bool = False
    # True when the model asked permission to search but could not — the UI
    # uses this to draw attention to the switch the user would have to flip.
    knowledge_base_access_requested: bool = False


def run_agent_turn(
    db: Session,
    user_id: str,
    conversation: Conversation,
    leaf_message_id: str,
    use_rag: bool | None = None,
) -> AgentTurnResult:
    provider_name = get_llm_provider(db, user_id)
    chat_model = get_chat_model(provider_name)

    # Agent Mode is read from the message being answered, not from the
    # conversation default, so a turn is always run under the toggle state the
    # user actually sent it with. This also makes the edit/regenerate path
    # (point 6) inherit the right mode for free: an edited message keeps its
    # original agent_mode_at_send.
    leaf_message = db.get(Message, leaf_message_id)
    agent_mode_enabled = bool(leaf_message and leaf_message.agent_mode_at_send)

    # Tools are bound ONLY when Agent Mode is on. With the toggle off the model
    # is never shown them, so it cannot act on the world at all (point 4).
    tools = (
        build_langchain_tools(db, conversation.conversation_id, leaf_message_id)
        if agent_mode_enabled
        else []
    )

    # The knowledge base (point 9) is bound independently of Agent Mode:
    # reading a user's own documents is not acting on the world, so gating it
    # behind Agent Mode would be protecting them from their own files.
    #
    # It IS gated by their "My documents" switch, and that gate is this line —
    # with the switch off the model is handed a tool that can only ask
    # permission, never one that can read. See build_rag_tool.py.
    rag_tool = build_knowledge_base_tool(db, user_id, enabled=bool(use_rag))
    knowledge_base_instructions: str | None = None
    if rag_tool is not None:
        tools = [*tools, rag_tool]
        knowledge_base_instructions = knowledge_base_prompt(
            enabled=bool(use_rag), tool_name=rag_tool.name
        )

    # Unconditional: identity has to hold on every turn, including the ones
    # where the user has no documents and there is nothing situational to say.
    system_prompt = build_system_prompt(knowledge_base=knowledge_base_instructions)

    graph = build_chat_graph(chat_model, get_checkpointer(), tools)

    context_messages = build_context_from_leaf(
        db, leaf_message_id, conversation.context_start_message_id
    )
    context_messages = [SystemMessage(content=system_prompt), *context_messages]

    # The DB parent_message_id chain is the ONLY source of truth for context.
    # The checkpointer persists state per thread_id and its add_messages
    # reducer *merges* into what it already holds, so without this explicit
    # reset it re-injects history the DB has moved past — which silently
    # resurrects messages that an edit pruned (point 6) or that compaction
    # excluded (point 7). REMOVE_ALL_MESSAGES clears the stored list first,
    # then the rebuilt chain below becomes the whole state for this turn.
    # The checkpointer is still wired up because tool-calling (point 8) and
    # interrupt()-based HITL need per-thread state within a turn.
    turn_messages = [RemoveMessage(id=REMOVE_ALL_MESSAGES), *context_messages]

    # Each tool call costs two graph steps (model, then tool), and a real browser
    # task is many calls: open, observe, type, type, click, observe, screenshot.
    # The default of 25 cuts such a task off midway, leaving the browser parked
    # on a half-filled form. Plain chat never approaches either number.
    recursion_limit = 80 if tools else 25

    try:
        result = graph.invoke(
            {"messages": turn_messages},
            config={
                "configurable": {"thread_id": conversation.conversation_id},
                "recursion_limit": recursion_limit,
            },
        )
    except Exception as exc:
        # Provider-side failures (rate limit, overloaded model, network) are
        # routine, not bugs — surface a clean 503 instead of leaking a raw
        # traceback as a 500. Broad except is deliberate: Ollama and Gemini
        # raise different exception types for the same class of failure.
        raise LlmProviderError(f"{provider_name} provider call failed: {exc}") from exc
    # The SCREENSHOT_SAVED marker is plumbing for the UI, and the model sees it
    # in the tool results — so it sometimes copies it into its own answer. Strip
    # it before the text is stored and shown to a person.
    ai_content = strip_markers(message_text(result["messages"][-1].content))

    # Both read from what the model actually DID, not from what it was allowed
    # to do — the badge on a reply has to mean a real search happened.
    called = _tools_called(result["messages"])

    assistant_message = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation.conversation_id,
        parent_message_id=leaf_message_id,
        role="assistant",
        content=ai_content,
        token_count=count_tokens(ai_content),
    )
    db.add(assistant_message)
    db.flush()

    conversation.active_leaf_message_id = assistant_message.message_id
    conversation.updated_at = now_sqlite_format()
    recompute_context_token_count(db, conversation)
    db.commit()
    db.refresh(assistant_message)
    return AgentTurnResult(
        message=assistant_message,
        used_knowledge_base=SEARCH_TOOL_NAME in called,
        knowledge_base_access_requested=ACCESS_REQUEST_TOOL_NAME in called,
    )


def _tools_called(messages: list) -> set[str]:
    """The names of every tool the model invoked this turn.

    Read from the AI messages' tool_calls rather than from the ToolMessages
    they produced, because a search that failed still counts as the model
    having decided to use the documents — which is what the badge reflects.
    """
    return {
        call["name"]
        for message in messages
        for call in (getattr(message, "tool_calls", None) or [])
        if call.get("name")
    }
