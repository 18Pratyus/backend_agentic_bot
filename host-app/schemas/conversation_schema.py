from pydantic import BaseModel, ConfigDict


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    conversation_id: str
    title: str | None
    agent_mode_default: bool
    active_leaf_message_id: str | None
    context_token_count: int
    is_archived: bool
    created_at: str
    updated_at: str


class ToggleAgentModeRequest(BaseModel):
    enabled: bool
