"""Mirror of frontend/agentbot-next-app/lib/db/schema.ts.

Used ONLY to build isolated in-memory databases for tests. The running app
never executes this against the shared file — Next.js owns that schema and
creates it on its own startup. If schema.ts changes, update this file too.
"""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
  user_id TEXT PRIMARY KEY,
  username TEXT UNIQUE NOT NULL,
  email TEXT UNIQUE NOT NULL,
  password_hash TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS refresh_tokens (
  token_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  token_hash TEXT NOT NULL,
  device_info TEXT,
  revoked INTEGER NOT NULL DEFAULT 0,
  expires_at TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user ON refresh_tokens(user_id);

CREATE TABLE IF NOT EXISTS conversations (
  conversation_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  title TEXT,
  agent_mode_default INTEGER NOT NULL DEFAULT 0,
  active_leaf_message_id TEXT,
  context_start_message_id TEXT,
  context_token_count INTEGER NOT NULL DEFAULT 0,
  is_archived INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id);

CREATE TABLE IF NOT EXISTS messages (
  message_id TEXT PRIMARY KEY,
  conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
  parent_message_id TEXT REFERENCES messages(message_id) ON DELETE CASCADE,
  role TEXT NOT NULL CHECK (role IN ('human','assistant')),
  message_kind TEXT NOT NULL DEFAULT 'normal' CHECK (message_kind IN ('normal','summary','tool_activity')),
  content TEXT NOT NULL,
  agent_mode_at_send INTEGER,
  checkpoint_id TEXT,
  token_count INTEGER,
  is_edited INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_messages_parent ON messages(parent_message_id);

CREATE TABLE IF NOT EXISTS mcp_servers (
  server_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  transport TEXT,
  status TEXT NOT NULL DEFAULT 'disconnected',
  last_connected_at TEXT
);

CREATE TABLE IF NOT EXISTS mcp_tools (
  tool_id TEXT PRIMARY KEY,
  server_id TEXT NOT NULL REFERENCES mcp_servers(server_id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  description TEXT,
  input_schema TEXT,
  is_enabled INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS mcp_tool_calls (
  tool_call_id TEXT PRIMARY KEY,
  message_id TEXT NOT NULL REFERENCES messages(message_id) ON DELETE CASCADE,
  tool_id TEXT REFERENCES mcp_tools(tool_id),
  input_params TEXT,
  output_result TEXT,
  status TEXT CHECK (status IN ('success','error','timeout')),
  duration_ms INTEGER,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS compaction_events (
  compaction_id TEXT PRIMARY KEY,
  conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
  strategy TEXT CHECK (strategy IN ('summarize_all','keep_last_50pct','summarize_old60_keep_new40')),
  trigger_type TEXT CHECK (trigger_type IN ('auto_hitl','manual')),
  messages_before_count INTEGER,
  tokens_before INTEGER,
  tokens_after INTEGER,
  summary_message_id TEXT REFERENCES messages(message_id),
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS user_preferences (
  preference_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  category TEXT,
  key TEXT,
  value TEXT,
  confidence_score REAL NOT NULL DEFAULT 0.5,
  evidence_count INTEGER NOT NULL DEFAULT 1,
  source_conversation_id TEXT REFERENCES conversations(conversation_id),
  updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS rag_agents (
  rag_agent_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  agent_name TEXT NOT NULL,
  storage_mode TEXT NOT NULL DEFAULT 'platform' CHECK (storage_mode IN ('platform','own_infra')),
  pinecone_index TEXT NOT NULL,
  pinecone_namespace TEXT NOT NULL,
  embedding_model TEXT NOT NULL,
  embedding_dimension INTEGER NOT NULL,
  vector_count INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','disabled')),
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  last_used_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_rag_agents_user ON rag_agents(user_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_rag_agents_namespace
  ON rag_agents(pinecone_index, pinecone_namespace);

CREATE TABLE IF NOT EXISTS rag_jobs (
  rag_job_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  conversation_id TEXT REFERENCES conversations(conversation_id),
  rag_agent_id TEXT REFERENCES rag_agents(rag_agent_id),
  storage_mode TEXT NOT NULL DEFAULT 'platform' CHECK (storage_mode IN ('platform','own_infra')),
  source_type TEXT CHECK (source_type IN ('file_upload','pasted_text')),
  source_ref TEXT,
  source_filename TEXT,
  char_count INTEGER,
  word_count INTEGER,
  chunk_size INTEGER,
  chunk_overlap INTEGER,
  chunk_count INTEGER,
  embedded_count INTEGER NOT NULL DEFAULT 0,
  embedding_model TEXT,
  embedding_dimension INTEGER,
  status TEXT CHECK (status IN ('pending','extracting','chunking','embedding','completed','failed')),
  pinecone_namespace TEXT,
  progress_percent INTEGER NOT NULL DEFAULT 0,
  estimated_completion_at TEXT,
  error_message TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  started_at TEXT,
  completed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_rag_jobs_user ON rag_jobs(user_id);
"""
