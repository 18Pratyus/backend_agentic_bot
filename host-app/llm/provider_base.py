"""Contract every provider_<name>.py must satisfy: one function that returns
a ready-to-use LangChain chat model. No other coupling to the rest of the app."""

from typing import Protocol

from langchain_core.language_models.chat_models import BaseChatModel


class ChatModelBuilder(Protocol):
    def __call__(self) -> BaseChatModel: ...
