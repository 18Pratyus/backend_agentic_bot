"""Screenshots reaching the chat: filename extraction, safety, and ordering."""

import uuid

from sqlalchemy import text

from business_logic.mcp.extract_screenshot import (
    SAVED_PREFIX,
    extract_screenshots,
    is_safe_filename,
    strip_markers,
)
from business_logic.mcp.list_message_screenshots import list_message_screenshots
from database.models import McpToolCall

SHOT_A = "proof-20260821-192613-205.png"
SHOT_B = "proof-20260821-192702-118.png"


def _reply(*names):
    return "\n".join(f"{SAVED_PREFIX}{n}\nScreenshot captured." for n in names)


# ---- filename extraction ----

def test_extracts_filename():
    assert extract_screenshots(_reply(SHOT_A)) == [SHOT_A]


def test_extracts_several_in_order():
    assert extract_screenshots(_reply(SHOT_A, SHOT_B)) == [SHOT_A, SHOT_B]


def test_reply_without_a_screenshot():
    assert extract_screenshots("Opened: https://example.com") == []


def test_handles_none_and_empty():
    assert extract_screenshots(None) == []
    assert extract_screenshots("") == []


# ---- safety: the filename becomes a filesystem path ----

def test_accepts_a_real_screenshot_name():
    assert is_safe_filename(SHOT_A)


def test_rejects_path_traversal():
    for bad in ("../../etc/passwd",
                "../secret.png",
                "/etc/passwd",
                "proof-20260821-192613-205.png/../../x",
                "subdir/proof-20260821-192613-205.png"):
        assert not is_safe_filename(bad), f"{bad!r} was accepted"


def test_rejects_other_files():
    for bad in ("agentbot.db", "proof.png", "", "proof-2026-192613-205.png",
                "proof-20260821-192613-205.jpg", "live.png"):
        assert not is_safe_filename(bad), f"{bad!r} was accepted"


def test_traversal_is_not_extracted_from_a_reply():
    """A crafted reply must not smuggle a path through extraction."""
    assert extract_screenshots(f"{SAVED_PREFIX}../../../etc/passwd") == []


# ---- marker stripping ----

def test_strip_markers_removes_the_marker_line():
    out = strip_markers(f"Here is your proof.\n{SAVED_PREFIX}{SHOT_A}")
    assert SAVED_PREFIX not in out
    assert "Here is your proof." in out


def test_strip_markers_keeps_ordinary_text():
    assert strip_markers("All done.") == "All done."


def test_strip_markers_handles_none():
    assert strip_markers(None) == ""


# ---- reading back from the audit log ----

def _seed_message(db) -> str:
    user_id, conversation_id = str(uuid.uuid4()), str(uuid.uuid4())
    message_id = str(uuid.uuid4())
    db.execute(text("INSERT INTO users (user_id, username, email, password_hash) "
                    "VALUES (:u, :n, :e, 'x')"),
               {"u": user_id, "n": f"t-{user_id[:8]}", "e": f"{user_id[:8]}@e.test"})
    db.execute(text("INSERT INTO conversations (conversation_id, user_id) VALUES (:c, :u)"),
               {"c": conversation_id, "u": user_id})
    db.execute(text("INSERT INTO messages (message_id, conversation_id, role, content) "
                    "VALUES (:m, :c, 'human', 'prove it')"),
               {"m": message_id, "c": conversation_id})
    db.commit()
    return message_id


def _log_call(db, message_id, output, created_at):
    db.add(McpToolCall(
        tool_call_id=str(uuid.uuid4()),
        message_id=message_id,
        output_result=output,
        status="success",
        duration_ms=10,
        created_at=created_at,
    ))
    db.commit()


def test_lists_screenshots_for_a_message(db_session):
    message_id = _seed_message(db_session)
    _log_call(db_session, message_id, _reply(SHOT_A), "2026-08-21 19:26:13")
    assert list_message_screenshots(db_session, message_id) == [SHOT_A]


def test_lists_in_capture_order(db_session):
    message_id = _seed_message(db_session)
    _log_call(db_session, message_id, _reply(SHOT_A), "2026-08-21 19:26:13")
    _log_call(db_session, message_id, _reply(SHOT_B), "2026-08-21 19:27:02")
    assert list_message_screenshots(db_session, message_id) == [SHOT_A, SHOT_B]


def test_order_holds_within_the_same_second(db_session):
    """created_at is only second-accurate and an agent easily takes two shots in
    one second. Ordering must fall back to insertion order, not a random UUID."""
    message_id = _seed_message(db_session)
    same_second = "2026-08-21 20:42:47"
    _log_call(db_session, message_id, _reply(SHOT_A), same_second)
    _log_call(db_session, message_id, _reply(SHOT_B), same_second)

    assert list_message_screenshots(db_session, message_id) == [SHOT_A, SHOT_B]


def test_ignores_calls_without_screenshots(db_session):
    message_id = _seed_message(db_session)
    _log_call(db_session, message_id, "Opened: https://example.com", "2026-08-21 19:26:00")
    _log_call(db_session, message_id, _reply(SHOT_A), "2026-08-21 19:26:13")
    assert list_message_screenshots(db_session, message_id) == [SHOT_A]


def test_no_duplicates(db_session):
    message_id = _seed_message(db_session)
    _log_call(db_session, message_id, _reply(SHOT_A), "2026-08-21 19:26:13")
    _log_call(db_session, message_id, _reply(SHOT_A), "2026-08-21 19:26:20")
    assert list_message_screenshots(db_session, message_id) == [SHOT_A]


def test_message_with_no_tool_calls(db_session):
    message_id = _seed_message(db_session)
    assert list_message_screenshots(db_session, message_id) == []


# ---- reload path: screenshots must survive a page refresh ----

def _seed_exchange(db):
    """A human message and the assistant reply to it, as the chat history has."""
    user_id, conversation_id = str(uuid.uuid4()), str(uuid.uuid4())
    human_id, assistant_id = str(uuid.uuid4()), str(uuid.uuid4())
    db.execute(text("INSERT INTO users (user_id, username, email, password_hash) "
                    "VALUES (:u, :n, :e, 'x')"),
               {"u": user_id, "n": f"t-{user_id[:8]}", "e": f"{user_id[:8]}@e.test"})
    db.execute(text("INSERT INTO conversations (conversation_id, user_id) VALUES (:c, :u)"),
               {"c": conversation_id, "u": user_id})
    db.execute(text("INSERT INTO messages (message_id, conversation_id, role, content) "
                    "VALUES (:m, :c, 'human', 'prove it')"),
               {"m": human_id, "c": conversation_id})
    db.execute(text("INSERT INTO messages (message_id, conversation_id, parent_message_id, "
                    "role, content) VALUES (:m, :c, :p, 'assistant', 'Done.')"),
               {"m": assistant_id, "c": conversation_id, "p": human_id})
    db.commit()
    return human_id, assistant_id


def test_assistant_message_inherits_parents_screenshots(db_session):
    """Tool calls are logged against the HUMAN message (the assistant one does
    not exist while tools run), but the user reads the proof as part of the
    answer — so the assistant bubble must carry them."""
    from database.models import Message

    from business_logic.mcp.list_message_screenshots import attach_screenshots

    human_id, assistant_id = _seed_exchange(db_session)
    _log_call(db_session, human_id, _reply(SHOT_A), "2026-08-21 19:26:13")

    messages = [db_session.get(Message, human_id), db_session.get(Message, assistant_id)]
    attach_screenshots(db_session, messages)

    assert messages[1].screenshots == [SHOT_A], "assistant reply lost its proof"


def test_attach_screenshots_serialises_into_the_api_response(db_session):
    """The whole point is what reaches the browser, so assert on the schema."""
    from database.models import Message

    from business_logic.mcp.list_message_screenshots import attach_screenshots
    from schemas.message_schema import MessageOut

    human_id, assistant_id = _seed_exchange(db_session)
    _log_call(db_session, human_id, _reply(SHOT_A, SHOT_B), "2026-08-21 19:26:13")

    messages = [db_session.get(Message, human_id), db_session.get(Message, assistant_id)]
    attach_screenshots(db_session, messages)
    serialised = [MessageOut.model_validate(m) for m in messages]

    assert serialised[1].screenshots == [SHOT_A, SHOT_B]


def test_messages_without_screenshots_serialise_to_empty(db_session):
    from database.models import Message

    from business_logic.mcp.list_message_screenshots import attach_screenshots
    from schemas.message_schema import MessageOut

    _human_id, assistant_id = _seed_exchange(db_session)
    messages = [db_session.get(Message, assistant_id)]
    attach_screenshots(db_session, messages)

    assert MessageOut.model_validate(messages[0]).screenshots == []
