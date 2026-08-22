from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from business_logic.compaction.check_threshold import context_usage_percent, needs_compaction
from business_logic.compaction.run_compaction import run_compaction
from business_logic.conversation.get_conversation import get_owned_conversation_or_404
from business_logic.preferences.get_llm_provider import get_llm_provider
from core.auth_dependency import get_current_user
from core.jwt_verify import AccessTokenClaims
from database.session import get_db
from llm.provider_registry import get_chat_model
from schemas.compaction_schema import ContextUsageOut, RunCompactionRequest, RunCompactionResponse

router = APIRouter(prefix="/conversations/{conversation_id}", tags=["compaction"])


@router.get("/context-usage", response_model=ContextUsageOut)
def get_context_usage(
    conversation_id: str,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    """Drives the circular % indicator, and tells the frontend when to pop
    the auto-compaction HITL prompt (point 7)."""
    conversation = get_owned_conversation_or_404(db, conversation_id, user.user_id)
    token_count = conversation.context_token_count
    return ContextUsageOut(
        context_token_count=token_count,
        usage_percent=context_usage_percent(token_count),
        needs_compaction=needs_compaction(token_count),
    )


@router.post("/compact", response_model=RunCompactionResponse)
def compact_conversation(
    conversation_id: str,
    body: RunCompactionRequest,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    conversation = get_owned_conversation_or_404(db, conversation_id, user.user_id)
    provider_name = get_llm_provider(db, user.user_id)
    chat_model = get_chat_model(provider_name)

    result = run_compaction(db, chat_model, conversation, body.strategy, body.trigger_type)
    return RunCompactionResponse(
        compaction_event_id=result.compaction_event_id,
        tokens_before=result.tokens_before,
        tokens_after=result.tokens_after,
    )
