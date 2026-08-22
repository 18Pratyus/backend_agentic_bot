"""Registry of what providers exist and what a chat settings UI can offer.

Adding a third provider later means: one new provider_<name>.py implementing
build_chat_model(), one new entry in PROVIDERS below. Nothing else changes.
"""

from dataclasses import dataclass
from typing import Literal

ProviderName = Literal["ollama", "gemini"]


@dataclass(frozen=True)
class ProviderInfo:
    name: ProviderName
    display_name: str
    default_model: str


PROVIDERS: dict[ProviderName, ProviderInfo] = {
    "ollama": ProviderInfo(name="ollama", display_name="Ollama (cloud)", default_model="gpt-oss:20b"),
    "gemini": ProviderInfo(
        name="gemini", display_name="Gemini 3.5 Flash-Lite", default_model="gemini-3.5-flash-lite"
    ),
}


def is_valid_provider(name: str) -> bool:
    return name in PROVIDERS
