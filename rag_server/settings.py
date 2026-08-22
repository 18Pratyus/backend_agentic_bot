"""
Every tunable value for the Self-RAG MCP server, in ONE place.

Like the browser server, this process has no brain: it does not decide what to
chunk, how big the chunks should be, or when a job should run. Those are the
host-app's calls (business_logic/rag/chunk_rules.py). What lives here is only
what this process needs to physically do the work — which model to call, which
index to write to, how many items to send per request.

Secrets are read from the host-app's secret/.env rather than a second file of
their own. One place to rotate a key beats two that can drift apart.
"""

import os
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = BASE_DIR.parent
ENV_FILE = BACKEND_DIR / "host-app" / "secret" / ".env"


def _env(name: str, default: str = "") -> str:
    """Read a setting, letting a real environment variable win over the file.

    That order matters for deployment: containers and CI inject configuration
    as environment variables, and they must not be overridden by whatever .env
    happens to be baked into the image.
    """
    if name in os.environ:
        return os.environ[name]
    # dotenv_values, not load_dotenv: this server is spawned as a subprocess of
    # the host-app and must not mutate the parent's environment as a side effect.
    # Keys are stripped because a stray "KEY =value" in a hand-edited .env is a
    # typo, not a different setting.
    values = {k.strip(): v for k, v in dotenv_values(ENV_FILE).items()} if ENV_FILE.exists() else {}
    return values.get(name) or default


# ---------------- Embeddings (Google Gemini) ----------------
GEMINI_API_KEY = _env("GEMINI_API_KEY")

# gemini-embedding-001 supports Matryoshka truncation, so one model serves any
# width from 128 to 3072. 768 is the platform default — see host-app
# core/config.py for why, and for what changing it costs.
EMBEDDING_MODEL = _env("RAG_EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIMENSION = int(_env("RAG_EMBEDDING_DIMENSION", "768"))

# Gemini's embed_content takes a list. 100 chunks per call keeps requests well
# under the payload limit while cutting round-trips by two orders of magnitude
# versus one call per chunk.
EMBED_BATCH_SIZE = 100

# task_type is not cosmetic: gemini-embedding-001 produces DIFFERENT vectors for
# the same text depending on it. Documents and the questions asked about them
# must use this matched pair, or similarity search silently degrades.
EMBED_TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
EMBED_TASK_QUERY = "RETRIEVAL_QUERY"

# ---------------- Vector store (Pinecone) ----------------
PINECONE_API_KEY = _env("PINECONE_API_KEY")
PINECONE_INDEX_NAME = _env("PINECONE_INDEX_NAME", "agentbot-selfrag")
PINECONE_CLOUD = _env("PINECONE_CLOUD", "aws")
PINECONE_REGION = _env("PINECONE_REGION", "us-east-1")

# cosine, because embeddings are direction-not-magnitude: two passages about the
# same topic point the same way regardless of how long they are.
PINECONE_METRIC = "cosine"

# Pinecone caps an upsert request by payload size. 96 vectors of 768 floats sits
# comfortably inside it with metadata attached.
UPSERT_BATCH_SIZE = 96

# A newly created serverless index is not immediately writable.
INDEX_READY_TIMEOUT_S = 90
INDEX_READY_POLL_S = 2.0

# ---------------- Retrieval ----------------
DEFAULT_TOP_K = 5
MAX_TOP_K = 20

# Pinecone metadata has a per-vector size limit, and the chunk text is stored
# there so retrieval can return the passage itself rather than a second lookup.
# Chunks never approach this (the largest bucket is 2,200 chars), so truncation
# here is a guard against a caller passing something unexpected, not a routine path.
MAX_METADATA_TEXT_CHARS = 8_000
