from sqlalchemy.orm import Session

from business_logic.conversation.get_conversation import get_owned_conversation_or_404
from database.models import Conversation


def toggle_agent_mode(db: Session, user_id: str, conversation_id: str, enabled: bool) -> Conversation:
    conversation = get_owned_conversation_or_404(db, conversation_id, user_id)
    conversation.agent_mode_default = enabled
    db.commit()
    db.refresh(conversation)
    return conversation
