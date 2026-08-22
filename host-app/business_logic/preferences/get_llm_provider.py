"""Reads which LLM provider a user has active. Falls back to the app-wide
default when the user has never touched the chat settings toggle."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.config import get_settings
from database.models import UserPreference

_CATEGORY = "settings"
_KEY = "llm_provider"


def get_llm_provider(db: Session, user_id: str) -> str:
    stmt = select(UserPreference.value).where(
        UserPreference.user_id == user_id,
        UserPreference.category == _CATEGORY,
        UserPreference.key == _KEY,
    )
    value = db.execute(stmt).scalar_one_or_none()
    return value or get_settings().default_llm_provider
