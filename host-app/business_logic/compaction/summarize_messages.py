"""Shared LLM call behind both summarize_all and summarize_old60_keep_new40
— compressing N messages into one paragraph is identical either way; only
which messages get selected differs between the two strategies."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage

from llm.message_text import message_text

_SUMMARY_PROMPT_PREFIX = (
    "Summarize the following conversation history into a concise paragraph "
    "that preserves the important facts, decisions, and context a continuing "
    "assistant would need. Write neutral prose, not a transcript.\n\n"
)


def summarize_messages(chat_model: BaseChatModel, messages: list[BaseMessage]) -> str:
    transcript = "\n".join(f"{message.type}: {message.content}" for message in messages)
    response = chat_model.invoke([HumanMessage(content=_SUMMARY_PROMPT_PREFIX + transcript)])
    return message_text(response.content).strip()
