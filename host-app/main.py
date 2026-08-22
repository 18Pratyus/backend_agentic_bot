import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # backend/ (for future mcp_client/mcp_server)
sys.path.insert(0, str(Path(__file__).resolve().parent))  # host-app/ (core, database, business_logic, ...)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agent.checkpointer import get_checkpointer
from api.chat_routes import router as chat_router
from api.compaction_routes import router as compaction_router
from api.conversation_routes import router as conversation_router
from api.mcp_routes import router as mcp_router
from api.rag_routes import router as rag_router
from api.settings_routes import router as settings_router
from business_logic.mcp.refresh_browser_catalog import refresh_browser_catalog
from core.config import get_settings
from core.exception_handlers import register_exception_handlers
from database.engine import get_engine
from database.session import get_session_factory
from mcp_runtime import browser_session_pool, mcp_loop, rag_client


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Engine and checkpointer are lazy/cached (database/engine.py,
    # agent/checkpointer.py) so merely importing the app doesn't force this —
    # calling them here means a real server run still fails fast on bad
    # config (missing secret, unwritable DB path) instead of on the first request.
    get_engine()
    get_checkpointer()

    # Mirror the browser server's tools into mcp_servers/mcp_tools so the UI's
    # tool list is built from what the server really exposes. Failure is logged,
    # not raised — no browser tools is a degraded app, not a dead one.
    db = get_session_factory()()
    try:
        refresh_browser_catalog(db)
    finally:
        db.close()

    yield

    # Browsers are child processes. Without this an interrupted or reloaded
    # server leaves Chromium windows running with no owner.
    browser_session_pool.close_all()
    # Same for the Self-RAG server — a subprocess with no owner once we exit.
    # Closed BEFORE the loop it runs on is torn down, or its pipes go with it.
    rag_client.close()
    mcp_loop.shutdown()


app = FastAPI(title="AgenticBot host-app", lifespan=lifespan)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)

app.include_router(conversation_router)
app.include_router(chat_router)
app.include_router(compaction_router)
app.include_router(settings_router)
app.include_router(mcp_router)
app.include_router(rag_router)


@app.get("/health")
def health_check():
    return {"status": "ok"}
