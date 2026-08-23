"""Maps business_logic exceptions to HTTP responses in one place, so routers
call business logic directly and never need their own try/except boilerplate.

ConversationAccessDeniedError maps to 404, not 403, deliberately — a
different user's conversation_id should look indistinguishable from one that
doesn't exist at all.
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from business_logic.compaction.run_compaction import (
    UnknownCompactionStrategyError,
    UnknownTriggerTypeError,
)
from business_logic.conversation.exceptions import (
    ConversationAccessDeniedError,
    ConversationNotFoundError,
)
from business_logic.preferences.set_llm_provider import InvalidProviderError
from business_logic.rag.exceptions import (
    RagAgentNotFoundError,
    RagJobNotFoundError,
    RagSourceTooLargeError,
    RagSourceTooSmallError,
    RagSourceTypeError,
    RagStorageModeUnavailableError,
)
from business_logic.rag.namespace import InvalidNamespaceError
from business_logic.time_travel.edit_message import MessageNotEditableError, MessageNotFoundError
from llm.errors import LlmProviderError


def _not_found(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


def _bad_request(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _provider_unavailable(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ConversationNotFoundError, _not_found)
    app.add_exception_handler(ConversationAccessDeniedError, _not_found)
    app.add_exception_handler(MessageNotFoundError, _not_found)
    app.add_exception_handler(MessageNotEditableError, _bad_request)
    app.add_exception_handler(InvalidProviderError, _bad_request)
    app.add_exception_handler(UnknownCompactionStrategyError, _bad_request)
    app.add_exception_handler(UnknownTriggerTypeError, _bad_request)
    app.add_exception_handler(LlmProviderError, _provider_unavailable)
    # Self-RAG. Every one of these is something the USER can act on — trim the
    # document, pick a different file, build a knowledge base first — so they
    # are 4xx with the message shown as written, not logged-and-generic 500s.
    app.add_exception_handler(RagJobNotFoundError, _not_found)
    app.add_exception_handler(RagAgentNotFoundError, _not_found)
    app.add_exception_handler(RagSourceTooLargeError, _bad_request)
    app.add_exception_handler(RagSourceTooSmallError, _bad_request)
    app.add_exception_handler(RagSourceTypeError, _bad_request)
    app.add_exception_handler(RagStorageModeUnavailableError, _bad_request)
    app.add_exception_handler(InvalidNamespaceError, _bad_request)
    # The 60/40 and keep-last-50 strategies raise plain ValueError for a
    # chain too short to split meaningfully — genuinely a bad request, not a
    # server error, so it gets the same 400 treatment.
    app.add_exception_handler(ValueError, _bad_request)
