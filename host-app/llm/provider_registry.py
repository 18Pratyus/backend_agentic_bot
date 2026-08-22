"""Single entry point the rest of the app uses to get a chat model — nothing
outside llm/ should import provider_ollama/provider_gemini directly."""

from langchain_core.language_models.chat_models import BaseChatModel

from llm.model_config import ProviderName, is_valid_provider
from llm.provider_base import ChatModelBuilder
from llm.provider_gemini import build_chat_model as build_gemini
from llm.provider_ollama import build_chat_model as build_ollama

_BUILDERS: dict[ProviderName, ChatModelBuilder] = {
    "ollama": build_ollama,
    "gemini": build_gemini,
}


class UnknownProviderError(ValueError):
    pass


def get_chat_model(provider_name: str) -> BaseChatModel:
    if not is_valid_provider(provider_name):
        raise UnknownProviderError(f"Unknown LLM provider: {provider_name!r}")
    return _BUILDERS[provider_name]()
