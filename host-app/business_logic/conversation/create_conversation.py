"""Writes the conversation row. Called lazily — from send_message, on the
first message of a chat — never at 'New Chat' click time. The frontend
generates the UUID and routes to it immediately; this just persists it once
there's actually something to persist. conversation_id doubles as the
LangGraph thread_id everywhere downstream."""

from sqlalchemy.orm import Session

from database.models import Conversation


def create_conversation(
    db: Session, conversation_id: str, user_id: str, agent_mode_default: bool = False
) -> Conversation:
    conversation = Conversation(
        conversation_id=conversation_id,
        user_id=user_id,
        agent_mode_default=agent_mode_default,
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation
