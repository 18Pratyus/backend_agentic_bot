"""Ollama-cloud provider (https://ollama.com) — Bearer-token auth over the
same chat API as local Ollama, just a different host.

client_kwargs merges into both the sync and async httpx clients ChatOllama
builds internally (confirmed from langchain_ollama source, not the public
API docs) — one dict covers both invoke() and ainvoke().
"""

from langchain_ollama import ChatOllama

from core.config import get_settings


def build_chat_model() -> ChatOllama:
    settings = get_settings()
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        client_kwargs={"headers": {"Authorization": f"Bearer {settings.ollama_api_key}"}},
    )
