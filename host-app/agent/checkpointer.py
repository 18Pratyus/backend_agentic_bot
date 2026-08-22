"""LangGraph's own state store — deliberately a separate local SQLite file
from the shared db/agentbot.db (per docs/PRODUCT_FLOWS_AND_SCHEMA.md: the app
DB only keeps a pointer via messages.checkpoint_id, LangGraph owns the actual
state). thread_id passed at invoke time is always conversation_id — one
identifier, not two.

get_checkpointer() is lazy/cached (same reasoning as database/engine.py):
importing this module shouldn't open a real sqlite connection as a side
effect of, say, some other module just needing a type from a sibling file.
"""

import sqlite3
from functools import lru_cache
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

_CHECKPOINT_DB_PATH = Path(__file__).resolve().parents[1] / "database" / "langgraph_checkpoints.db"


@lru_cache
def get_checkpointer() -> SqliteSaver:
    conn = sqlite3.connect(str(_CHECKPOINT_DB_PATH), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver
