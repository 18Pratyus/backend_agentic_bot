"""Writes the user's chosen LLM provider (chat settings toggle: Ollama vs
Gemini). Upserts into user_preferences rather than inserting duplicates."""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import UserPreference
from database.timestamps import now_sqlite_format
from llm.model_config import is_valid_provider

_CATEGORY = "settings"
_KEY = "llm_provider"


class InvalidProviderError(ValueError):
    pass


def set_llm_provider(db: Session, user_id: str, provider_name: str) -> UserPreference:
    if not is_valid_provider(provider_name):
        raise InvalidProviderError(f"Unknown LLM provider: {provider_name!r}")

    stmt = select(UserPreference).where(
        UserPreference.user_id == user_id,
        UserPreference.category == _CATEGORY,
        UserPreference.key == _KEY,
    )
    existing = db.execute(stmt).scalar_one_or_none()

    if existing is not None:
        existing.value = provider_name
        existing.updated_at = now_sqlite_format()
        db.commit()
        db.refresh(existing)
        return existing

    preference = UserPreference(
        preference_id=str(uuid.uuid4()),
        user_id=user_id,
        category=_CATEGORY,
        key=_KEY,
        value=provider_name,
    )
    db.add(preference)
    db.commit()
    db.refresh(preference)
    return preference
