"""Chat settings: which LLM provider (Ollama-cloud vs Gemini 2.5 Flash-Lite)
this user currently has active. Backs the two-option switch in the chatbot
settings UI."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from business_logic.preferences.get_llm_provider import get_llm_provider
from business_logic.preferences.set_llm_provider import set_llm_provider
from core.auth_dependency import get_current_user
from core.jwt_verify import AccessTokenClaims
from database.session import get_db
from schemas.settings_schema import LlmProviderOut, SetLlmProviderRequest

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("/llm-provider", response_model=LlmProviderOut)
def get_active_llm_provider(
    db: Session = Depends(get_db), user: AccessTokenClaims = Depends(get_current_user)
):
    return LlmProviderOut(provider=get_llm_provider(db, user.user_id))


@router.put("/llm-provider", response_model=LlmProviderOut)
def set_active_llm_provider(
    body: SetLlmProviderRequest,
    db: Session = Depends(get_db),
    user: AccessTokenClaims = Depends(get_current_user),
):
    preference = set_llm_provider(db, user.user_id, body.provider)
    return LlmProviderOut(provider=preference.value)
