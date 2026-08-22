"""Owns the single SQLAlchemy Engine for the shared SQLite file.

That file (frontend/agentbot-next-app/db/agentbot.db) already has its schema
created by Next.js on startup (lib/db/schema.ts, CREATE TABLE IF NOT EXISTS).
This module never calls create_all() against it — the TS schema is the one
source of truth for table shape; database/models.py just maps to it.

get_engine() is lazy (built on first call, cached after) rather than a
module-level side effect of importing this file — that way merely importing
database.engine (e.g. transitively, from a router module) doesn't force full
Settings validation. main.py's startup hook still calls get_engine() eagerly
so a real server run fails fast on bad config, same as before.
"""

from functools import lru_cache

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

from core.config import get_settings


@lru_cache
def get_engine() -> Engine:
    settings = get_settings()
    engine = create_engine(
        f"sqlite:///{settings.database_path}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _connection_record):
        # SQLite enforces FKs only when this pragma is set per-connection —
        # Next.js sets it too (lib/db/client.ts), so both sides agree.
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.close()

    return engine
