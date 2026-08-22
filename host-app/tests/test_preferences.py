import pytest

from business_logic.preferences.get_llm_provider import get_llm_provider
from business_logic.preferences.set_llm_provider import InvalidProviderError, set_llm_provider


def test_defaults_to_app_default_when_unset(db_session, seed_user):
    assert get_llm_provider(db_session, seed_user) == "ollama"


def test_set_then_get_returns_the_chosen_provider(db_session, seed_user):
    set_llm_provider(db_session, seed_user, "gemini")

    assert get_llm_provider(db_session, seed_user) == "gemini"


def test_set_twice_upserts_instead_of_duplicating(db_session, seed_user):
    set_llm_provider(db_session, seed_user, "gemini")
    set_llm_provider(db_session, seed_user, "ollama")

    assert get_llm_provider(db_session, seed_user) == "ollama"


def test_rejects_unknown_provider_name(db_session, seed_user):
    with pytest.raises(InvalidProviderError):
        set_llm_provider(db_session, seed_user, "gpt-5")
