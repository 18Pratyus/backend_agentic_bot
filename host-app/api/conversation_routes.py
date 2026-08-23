from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from business_logic.agent_mode.toggle_agent_mode import toggle_agent_mode
from business_logic.conversation.delete_conversation import delete_conversation
from business_logic.conversation.get_conversation import get_owned_conversation_or_404
from business_logic.conversation.list_conversations import list_conversations
from business_logic.messaging.build_context_from_leaf import get_message_chain
from core.auth_dependency import get_current_user
from core.jwt_verify import AccessTokenClaims
from database.session import get_db
from schemas.conversation_schema import ConversationOut, ToggleAgentModeRequest
from business_logic.mcp.list_message_screenshots import attach_screenshots
from schemas.message_schema import MessageOut

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("", response_model=list[ConversationOut])
def list_my_conversations(
    db: Session = Depends(get_db), user: AccessTokenClaims = Depends(get_current_user)
):
    return list_conversations(db, user.user_id)


@router.get("/{conversation_id}", response_model=ConversationOut)
def get_conversation_detail(
    conversation_id: str,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    return get_owned_conversation_or_404(db, conversation_id, user.user_id)


@router.get("/{conversation_id}/messages", response_model=list[MessageOut])
def get_conversation_messages(
    conversation_id: str,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    """Returns the active path only — the chain from the true root down to
    active_leaf_message_id — not every row in the conversation.

    This matters after an edit (point 6): editing message N creates a sibling
    N' and hard-deletes N's descendants, but N itself survives as a dead
    branch. Returning the raw table would render the stale pre-edit message
    right next to its replacement. Note this walks from the true root, NOT
    from context_start_message_id — compacted-away history stays scrollable
    in the UI, it's only excluded from what gets sent to the model."""
    conversation = get_owned_conversation_or_404(db, conversation_id, user.user_id)
    messages = get_message_chain(db, conversation.active_leaf_message_id)
    # So a reloaded conversation still shows the proof images the agent took,
    # instead of them existing only in the response that first produced them.
    attach_screenshots(db, messages)
    return messages


@router.delete("/{conversation_id}", status_code=204)
def delete_my_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    """204, not the deleted object: there is nothing left to return, and the
    client's next move is to drop it from the list either way."""
    delete_conversation(db, conversation_id, user.user_id)


@router.patch("/{conversation_id}/agent-mode", response_model=ConversationOut)
def set_agent_mode(
    conversation_id: str,
    body: ToggleAgentModeRequest,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    return toggle_agent_mode(db, user.user_id, conversation_id, body.enabled)
