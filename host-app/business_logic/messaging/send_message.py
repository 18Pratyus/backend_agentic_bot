"""The single entry point the chat API route calls. Ties together:
point 3 (lazy conversation creation on first message), point 4 (agent-mode
guard before running the graph), and run_agent_turn (LLM provider switch +
LangGraph agent, which is also where the knowledge base is bound — point 9).
Everything else in business_logic/ is a building block this function composes.

Note what is NOT here: any decision about whether a question is "about the
user's documents". That is the model's call, made by choosing to invoke the
knowledge-base tool it was given — see business_logic/rag/build_rag_tool.py.
"""

import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session

from business_logic.agent_mode.guard_action_when_off import guard_action_when_off
from business_logic.conversation.create_conversation import create_conversation
from business_logic.conversation.exceptions import ConversationAccessDeniedError
from business_logic.conversation.get_conversation import get_conversation
from business_logic.messaging.build_context_from_leaf import recompute_context_token_count
from business_logic.messaging.run_agent_turn import run_agent_turn
from database.models import Conversation, Message
from database.timestamps import now_sqlite_format
from llm.count_tokens import count_tokens


@dataclass(frozen=True)
class SendMessageResult:
    conversation: Conversation
    human_message: Message
    assistant_message: Message
    was_guided: bool  # True when agent mode was OFF and the guard fired
    used_knowledge_base: bool = False  # True when answered from the user's documents
    # True when the assistant asked to look at the documents but had no access.
    knowledge_base_access_requested: bool = False


def send_message(
    db: Session,
    user_id: str,
    conversation_id: str,
    content: str,
    agent_mode_enabled: bool,
    use_rag: bool | None = None,
) -> SendMessageResult:
    """use_rag is the user's knowledge-base switch for this message.

    It does NOT decide whether the documents are searched — the model does that.
    It sets the instruction the model is given: switched on means "reach for
    their documents whenever they might hold the answer", switched off means
    "leave them alone unless the user asks you to use them". Either way the
    model still has the tool, which is what lets "check my data" work mid-
    conversation without the user going to find a toggle first.
    """
    conversation = get_conversation(db, conversation_id)
    if conversation is None:
        conversation = create_conversation(
            db, conversation_id, user_id, agent_mode_default=agent_mode_enabled
        )
    elif conversation.user_id != user_id:
        raise ConversationAccessDeniedError(conversation_id)

    human_message = _append_message(
        db,
        conversation,
        parent_id=conversation.active_leaf_message_id,
        role="human",
        content=content,
        agent_mode_at_send=agent_mode_enabled,
    )

    guidance = guard_action_when_off(agent_mode_enabled, content)
    if guidance is not None:
        assistant_message = _append_message(
            db, conversation, parent_id=human_message.message_id, role="assistant", content=guidance
        )
        return SendMessageResult(conversation, human_message, assistant_message, was_guided=True)

    turn = run_agent_turn(
        db, user_id, conversation, human_message.message_id, use_rag=use_rag
    )
    return SendMessageResult(
        conversation,
        human_message,
        turn.message,
        was_guided=False,
        used_knowledge_base=turn.used_knowledge_base,
        knowledge_base_access_requested=turn.knowledge_base_access_requested,
    )


def _append_message(
    db: Session,
    conversation: Conversation,
    *,
    parent_id: str | None,
    role: str,
    content: str,
    agent_mode_at_send: bool | None = None,
) -> Message:
    """Flushing before the FK-bearing update matters: active_leaf_message_id
    isn't a tracked SQLAlchemy relationship, so nothing else guarantees the
    message row exists before the conversation row references it."""
    message = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation.conversation_id,
        parent_message_id=parent_id,
        role=role,
        content=content,
        agent_mode_at_send=agent_mode_at_send,
        token_count=count_tokens(content),
    )
    db.add(message)
    db.flush()

    conversation.active_leaf_message_id = message.message_id
    conversation.updated_at = now_sqlite_format()
    recompute_context_token_count(db, conversation)
    db.commit()
    db.refresh(message)
    return message
