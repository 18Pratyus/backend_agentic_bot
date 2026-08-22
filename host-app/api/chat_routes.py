from fastapi import APIRouter, BackgroundTasks, Depends
from sqlalchemy.orm import Session

from business_logic.conversation.generate_title import generate_title
from business_logic.mcp.list_message_screenshots import list_message_screenshots
from business_logic.messaging.send_message import send_message
from business_logic.preferences.get_llm_provider import get_llm_provider
from business_logic.time_travel.edit_message import edit_message
from core.auth_dependency import get_current_user
from core.jwt_verify import AccessTokenClaims
from database.session import get_db, get_session_factory
from llm.provider_registry import get_chat_model
from schemas.message_schema import (
    EditMessageRequest,
    EditMessageResponse,
    SendMessageRequest,
    SendMessageResponse,
)

router = APIRouter(prefix="/chat", tags=["chat"])


def _title_this_conversation_in_background(conversation_id: str, user_id: str, human_content: str, assistant_content: str) -> None:
    """Runs in its own DB session after the response has already gone out —
    title generation is a 'nice eventually' cheap LLM call, never something
    the user should wait on (point 3: 'auto-generated async ... patched in after')."""
    db = get_session_factory()()
    try:
        provider_name = get_llm_provider(db, user_id)
        chat_model = get_chat_model(provider_name)
        generate_title(db, chat_model, conversation_id, human_content, assistant_content)
    finally:
        db.close()


@router.post("/send", response_model=SendMessageResponse)
def send_chat_message(
    body: SendMessageRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    result = send_message(
        db, user.user_id, body.conversation_id, body.content,
        body.agent_mode_enabled, use_rag=body.use_rag,
    )

    if result.conversation.title is None and not result.was_guided:
        background_tasks.add_task(
            _title_this_conversation_in_background,
            result.conversation.conversation_id,
            user.user_id,
            result.human_message.content,
            result.assistant_message.content,
        )

    return SendMessageResponse(
        conversation=result.conversation,
        human_message=result.human_message,
        assistant_message=result.assistant_message,
        was_guided=result.was_guided,
        used_knowledge_base=result.used_knowledge_base,
        knowledge_base_access_requested=result.knowledge_base_access_requested,
        # Tool calls are logged against the message that triggered them, which is
        # the human one — the assistant message does not exist yet while tools run.
        screenshots=list_message_screenshots(db, result.human_message.message_id),
    )


@router.post("/messages/{message_id}/edit", response_model=EditMessageResponse)
def edit_chat_message(
    message_id: str,
    body: EditMessageRequest,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    result = edit_message(db, user.user_id, message_id, body.content)
    return EditMessageResponse(
        edited_message=result.edited_message,
        assistant_message=result.assistant_message,
        pruned_count=result.pruned_count,
    )
