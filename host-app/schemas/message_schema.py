from pydantic import BaseModel, ConfigDict

from schemas.conversation_schema import ConversationOut


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    message_id: str
    conversation_id: str
    parent_message_id: str | None
    role: str
    message_kind: str
    content: str
    is_edited: bool
    created_at: str

    # Screenshots captured while producing this reply. Populated only when the
    # message list is built by the conversation route, so a reloaded chat shows
    # its proof images again rather than losing them on refresh.
    screenshots: list[str] = []


class SendMessageRequest(BaseModel):
    conversation_id: str
    content: str
    agent_mode_enabled: bool = False

    # The user's Self-RAG switch for THIS message. None means they left it
    # alone, and the phrasing decides — see business_logic/rag/route_question.py.
    # Tri-state rather than bool: "off" and "didn't say" must stay distinguishable,
    # or an explicit opt-out becomes indistinguishable from the default.
    use_rag: bool | None = None


class SendMessageResponse(BaseModel):
    conversation: ConversationOut
    human_message: MessageOut
    assistant_message: MessageOut
    was_guided: bool

    # True when the answer came from the user's own documents. The UI badges the
    # reply with it, so a person can always tell which answers were grounded in
    # their material and which were the model talking.
    used_knowledge_base: bool = False

    # True when the assistant asked permission to look at the documents but had
    # no access to them. The UI highlights the switch the user would flip; it
    # never flips it for them, because the point of asking is that it is theirs
    # to answer.
    knowledge_base_access_requested: bool = False

    # Screenshot filenames the agent captured while answering, oldest first.
    # Render each with GET /mcp/screenshots/{filename}. Empty for plain chat.
    screenshots: list[str] = []


class EditMessageRequest(BaseModel):
    content: str


class EditMessageResponse(BaseModel):
    edited_message: MessageOut
    assistant_message: MessageOut
    pruned_count: int
