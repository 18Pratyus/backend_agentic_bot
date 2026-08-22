"""Auto-titles a conversation from its first exchange, one cheap LLM call.
Called as a background task after the first message pair is saved — never
blocks the chat response. chat_model is injected so this stays provider-
agnostic (works with either Ollama or Gemini) and testable without network calls.
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from llm.message_text import message_text
from sqlalchemy.orm import Session

from business_logic.conversation.get_conversation import get_conversation_or_404

_TITLE_PROMPT_TEMPLATE = (
    "Summarize this exchange as a short chat title: 5 words or fewer, "
    "no trailing punctuation, no surrounding quotes.\n\n"
    "User: {human}\nAssistant: {assistant}"
)
_MAX_TITLE_LENGTH = 80
_FALLBACK_TITLE = "New chat"


def generate_title(
    db: Session,
    chat_model: BaseChatModel,
    conversation_id: str,
    first_human_content: str,
    first_assistant_content: str,
) -> str:
    conversation = get_conversation_or_404(db, conversation_id)

    prompt = _TITLE_PROMPT_TEMPLATE.format(
        human=first_human_content[:500], assistant=first_assistant_content[:500]
    )
    response = chat_model.invoke([HumanMessage(content=prompt)])
    title = message_text(response.content).strip().strip('"').strip()[:_MAX_TITLE_LENGTH]

    conversation.title = title or _FALLBACK_TITLE
    db.commit()
    return conversation.title
