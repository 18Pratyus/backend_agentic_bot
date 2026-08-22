"""ORM mapping onto the shared SQLite file.

Table shape is owned by frontend/agentbot-next-app/lib/db/schema.ts (Next.js
runs that DDL on startup). This file must mirror those columns exactly — it
never creates or alters tables itself, only maps to what already exists.

Only the tables the Python backend actually touches are mapped here — which
is now all of them: mcp_* for browser automation (point 8), rag_* for
Self-RAG (point 9).
"""

from sqlalchemy import ForeignKey, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Both sides (Next.js's DEFAULT (datetime('now')) and this) must produce the
# same SQLite-native default so timestamps stay consistent regardless of
# which process wrote the row. Declaring it here means SQLAlchemy omits the
# column from INSERT when unset, letting SQLite's own clause fire — passing
# a Python None instead would insert a literal NULL and defeat the DB default.
_NOW = text("(datetime('now'))")


class Base(DeclarativeBase):
    pass


class User(Base):
    """Read-only from Python's side — Next.js owns all writes to this table."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(unique=True)
    email: Mapped[str] = mapped_column(unique=True)


class Conversation(Base):
    __tablename__ = "conversations"

    conversation_id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    title: Mapped[str | None] = mapped_column(default=None)
    agent_mode_default: Mapped[bool] = mapped_column(default=False)
    active_leaf_message_id: Mapped[str | None] = mapped_column(
        ForeignKey("messages.message_id"), default=None
    )
    context_start_message_id: Mapped[str | None] = mapped_column(
        ForeignKey("messages.message_id"), default=None
    )
    context_token_count: Mapped[int] = mapped_column(default=0)
    is_archived: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[str] = mapped_column(server_default=_NOW)
    updated_at: Mapped[str] = mapped_column(server_default=_NOW)

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        foreign_keys="Message.conversation_id",
        cascade="all, delete-orphan",
    )


class Message(Base):
    __tablename__ = "messages"

    message_id: Mapped[str] = mapped_column(primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.conversation_id"))
    parent_message_id: Mapped[str | None] = mapped_column(
        ForeignKey("messages.message_id"), default=None
    )
    role: Mapped[str]
    message_kind: Mapped[str] = mapped_column(default="normal")
    content: Mapped[str]
    agent_mode_at_send: Mapped[bool | None] = mapped_column(default=None)
    checkpoint_id: Mapped[str | None] = mapped_column(default=None)
    token_count: Mapped[int | None] = mapped_column(default=None)
    is_edited: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[str] = mapped_column(server_default=_NOW)

    conversation: Mapped["Conversation"] = relationship(
        back_populates="messages", foreign_keys=[conversation_id]
    )


class McpServer(Base):
    """One connected MCP server. Rows are written by the tool-catalog sync on
    connect, never hand-maintained — the server itself is the source of truth
    for what it is called and what it can do."""

    __tablename__ = "mcp_servers"

    server_id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]
    transport: Mapped[str | None] = mapped_column(default=None)
    status: Mapped[str] = mapped_column(default="disconnected")
    last_connected_at: Mapped[str | None] = mapped_column(default=None)

    tools: Mapped[list["McpTool"]] = relationship(
        back_populates="server", cascade="all, delete-orphan"
    )


class McpTool(Base):
    """One tool exposed by a server, discovered from its list_tools response.

    is_enabled is the only column a user owns — it backs the per-tool on/off
    switches in the sidebar, so it must survive a re-sync that refreshes every
    other column from the server.
    """

    __tablename__ = "mcp_tools"

    tool_id: Mapped[str] = mapped_column(primary_key=True)
    server_id: Mapped[str] = mapped_column(ForeignKey("mcp_servers.server_id"))
    name: Mapped[str]
    description: Mapped[str | None] = mapped_column(default=None)
    input_schema: Mapped[str | None] = mapped_column(default=None)  # JSON
    is_enabled: Mapped[bool] = mapped_column(default=True)

    server: Mapped["McpServer"] = relationship(back_populates="tools")


class McpToolCall(Base):
    """Audit log of every tool invocation, tied to the message that caused it.

    input_params/output_result are JSON text. Secrets are redacted before they
    reach this table — see business_logic/mcp/redact_tool_io.py.
    """

    __tablename__ = "mcp_tool_calls"

    tool_call_id: Mapped[str] = mapped_column(primary_key=True)
    message_id: Mapped[str] = mapped_column(ForeignKey("messages.message_id"))
    tool_id: Mapped[str | None] = mapped_column(
        ForeignKey("mcp_tools.tool_id"), default=None
    )
    input_params: Mapped[str | None] = mapped_column(default=None)
    output_result: Mapped[str | None] = mapped_column(default=None)
    status: Mapped[str | None] = mapped_column(default=None)
    duration_ms: Mapped[int | None] = mapped_column(default=None)
    created_at: Mapped[str] = mapped_column(server_default=_NOW)


class CompactionEvent(Base):
    __tablename__ = "compaction_events"

    compaction_id: Mapped[str] = mapped_column(primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.conversation_id"))
    strategy: Mapped[str]
    trigger_type: Mapped[str]
    messages_before_count: Mapped[int | None] = mapped_column(default=None)
    tokens_before: Mapped[int | None] = mapped_column(default=None)
    tokens_after: Mapped[int | None] = mapped_column(default=None)
    summary_message_id: Mapped[str | None] = mapped_column(
        ForeignKey("messages.message_id"), default=None
    )
    created_at: Mapped[str] = mapped_column(server_default=_NOW)


class UserPreference(Base):
    __tablename__ = "user_preferences"

    preference_id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    category: Mapped[str | None] = mapped_column(default=None)
    key: Mapped[str | None] = mapped_column(default=None)
    value: Mapped[str | None] = mapped_column(default=None)
    confidence_score: Mapped[float] = mapped_column(default=0.5)
    evidence_count: Mapped[int] = mapped_column(default=1)
    source_conversation_id: Mapped[str | None] = mapped_column(
        ForeignKey("conversations.conversation_id"), default=None
    )
    updated_at: Mapped[str] = mapped_column(server_default=_NOW)


class RagAgent(Base):
    """One user's RAG assistant — the row that makes a knowledge base usable.

    Created once, when that user's FIRST ingestion job completes. Everything
    needed to answer from their data later lives here: which index, which
    namespace, and which embedding model produced the vectors. Query time reads
    this row and nothing else, which is what lets a question be answered without
    the orchestrator re-deciding anything.

    embedding_model/embedding_dimension are stored per agent rather than read
    from settings: a question must be embedded by the SAME model that embedded
    the documents, so changing the platform default later must not silently
    start querying old namespaces with incompatible vectors.
    """

    __tablename__ = "rag_agents"

    rag_agent_id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    agent_name: Mapped[str]
    storage_mode: Mapped[str] = mapped_column(default="platform")
    pinecone_index: Mapped[str]
    pinecone_namespace: Mapped[str]
    embedding_model: Mapped[str]
    embedding_dimension: Mapped[int]
    vector_count: Mapped[int] = mapped_column(default=0)
    status: Mapped[str] = mapped_column(default="active")
    created_at: Mapped[str] = mapped_column(server_default=_NOW)
    last_used_at: Mapped[str | None] = mapped_column(default=None)

    jobs: Mapped[list["RagJob"]] = relationship(back_populates="agent")


class RagJob(Base):
    """One ingestion run: a document going from raw bytes to vectors.

    This is also the progress record the UI polls, which is why the counters
    (chunk_count, embedded_count, progress_percent) live on the row and are
    updated as work happens rather than written once at the end.

    Kept after completion on purpose: it is the history of what a user fed
    their assistant, and the only place a failure's error_message survives.
    """

    __tablename__ = "rag_jobs"

    rag_job_id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    conversation_id: Mapped[str | None] = mapped_column(
        ForeignKey("conversations.conversation_id"), default=None
    )
    rag_agent_id: Mapped[str | None] = mapped_column(
        ForeignKey("rag_agents.rag_agent_id"), default=None
    )
    storage_mode: Mapped[str] = mapped_column(default="platform")
    source_type: Mapped[str | None] = mapped_column(default=None)
    # Absolute path to the staged file. Pasted text is written to a file too,
    # so the pipeline downstream has exactly one input shape to handle.
    source_ref: Mapped[str | None] = mapped_column(default=None)
    source_filename: Mapped[str | None] = mapped_column(default=None)
    char_count: Mapped[int | None] = mapped_column(default=None)
    word_count: Mapped[int | None] = mapped_column(default=None)
    chunk_size: Mapped[int | None] = mapped_column(default=None)
    chunk_overlap: Mapped[int | None] = mapped_column(default=None)
    chunk_count: Mapped[int | None] = mapped_column(default=None)
    embedded_count: Mapped[int] = mapped_column(default=0)
    embedding_model: Mapped[str | None] = mapped_column(default=None)
    embedding_dimension: Mapped[int | None] = mapped_column(default=None)
    status: Mapped[str | None] = mapped_column(default=None)
    pinecone_namespace: Mapped[str | None] = mapped_column(default=None)
    progress_percent: Mapped[int] = mapped_column(default=0)
    estimated_completion_at: Mapped[str | None] = mapped_column(default=None)
    error_message: Mapped[str | None] = mapped_column(default=None)
    created_at: Mapped[str] = mapped_column(server_default=_NOW)
    started_at: Mapped[str | None] = mapped_column(default=None)
    completed_at: Mapped[str | None] = mapped_column(default=None)

    agent: Mapped["RagAgent | None"] = relationship(back_populates="jobs")
