from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Conversation


def list_conversations(db: Session, user_id: str, include_archived: bool = False) -> list[Conversation]:
    stmt = select(Conversation).where(Conversation.user_id == user_id)
    if not include_archived:
        stmt = stmt.where(Conversation.is_archived.is_(False))
    stmt = stmt.order_by(Conversation.updated_at.desc())
    return list(db.execute(stmt).scalars().all())
