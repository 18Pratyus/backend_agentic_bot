"""Single source of truth for backend configuration. Every other module reads
settings through get_settings() instead of touching os.environ directly."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

HOST_APP_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = HOST_APP_DIR.parent
PROJECT_ROOT = HOST_APP_DIR.parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "frontend" / "agentbot-next-app" / "db" / "agentbot.db"

# Where the browser MCP server writes its screenshots. The host-app only ever
# READS from here — the server owns writing — but it has to serve the files,
# since the directory is not otherwise reachable from a browser.
SCREENSHOTS_DIR = BACKEND_DIR / "mcp_server" / "screenshots"

# Where uploaded (and pasted) RAG sources are staged before ingestion. The
# host-app WRITES here and the rag_server READS from here by absolute path,
# so both processes must be on the same machine — which they are, both being
# local subprocesses of one deployment.
RAG_UPLOADS_DIR = HOST_APP_DIR / "uploads" / "rag"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=HOST_APP_DIR / "secret" / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # A blank "KEY=" line in .env.example (left blank intentionally, e.g.
        # DATABASE_PATH) must fall through to the field default below, not
        # override it with an empty string — pydantic-settings does the
        # latter unless told otherwise.
        env_ignore_empty=True,
    )

    # Auth — must match frontend/agentbot-next-app JWT_ACCESS_SECRET exactly.
    jwt_access_secret: str

    # Shared SQLite file that Next.js already owns the schema for.
    database_path: Path = DEFAULT_DATABASE_PATH

    # LLM providers
    default_llm_provider: str = "ollama"
    ollama_base_url: str = "https://ollama.com"
    ollama_api_key: str = ""
    ollama_model: str = "gemma4:31b-cloud"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash-lite"

    # --- Self-RAG (point 9) ---
    # One index for the whole platform, one namespace per user inside it.
    # Namespaces are what Pinecone provides for exactly this: tenant isolation
    # without multiplying indexes (and their per-index cost and quota).
    pinecone_api_key: str = ""
    pinecone_index_name: str = "agentbot-selfrag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # gemini-embedding-001 is a Matryoshka model: it can be truncated to a
    # smaller width at request time. 768 scores within noise of the full 3072
    # on MTEB while storing a quarter of the floats, so it is the default.
    #
    # Changing either value INVALIDATES every existing namespace — a Pinecone
    # index has one fixed dimension, and vectors from a different model are not
    # comparable even at the same width. Existing agents keep the model and
    # dimension they were built with (see RagAgent), so a change here only
    # affects knowledge bases created after it.
    rag_embedding_model: str = "gemini-embedding-001"
    rag_embedding_dimension: int = 768

    app_env: str = "development"
    cors_origins: str = "http://localhost:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
