"""Gemini provider via Google AI Studio (API key, not Vertex)."""

from langchain_google_genai import ChatGoogleGenerativeAI

from core.config import get_settings


def build_chat_model() -> ChatGoogleGenerativeAI:
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        # Default retries with exponential backoff (2+4+8+16+32s) turn any
        # real failure — bad model name, invalid key — into a ~60s hang
        # before the caller sees anything. Fail fast instead.
        max_retries=1,
    )
