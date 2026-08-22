class ConversationNotFoundError(Exception):
    def __init__(self, conversation_id: str):
        super().__init__(f"Conversation not found: {conversation_id}")
        self.conversation_id = conversation_id


class ConversationAccessDeniedError(Exception):
    """A conversation_id resolved to a real row, but it belongs to a
    different user. Callers should treat this the same as not-found (404,
    not 403) so a guessed/leaked UUID can't be used to probe which
    conversation IDs exist."""

    def __init__(self, conversation_id: str):
        super().__init__(f"Conversation not owned by this user: {conversation_id}")
        self.conversation_id = conversation_id
