from pydantic import BaseModel, ConfigDict


class McpToolOut(BaseModel):
    """One tool, as the sidebar's on/off switch needs it."""

    model_config = ConfigDict(from_attributes=True)

    tool_id: str
    server_id: str
    name: str
    description: str | None
    is_enabled: bool


class McpServerOut(BaseModel):
    """One server plus the tools it exposes."""

    model_config = ConfigDict(from_attributes=True)

    server_id: str
    name: str
    transport: str | None
    status: str
    last_connected_at: str | None
    tools: list[McpToolOut]


class SetToolEnabledRequest(BaseModel):
    is_enabled: bool


class BrowserSessionOut(BaseModel):
    """Whether this conversation currently has a browser open."""

    conversation_id: str
    is_open: bool
