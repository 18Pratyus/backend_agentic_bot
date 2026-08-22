"""Point 4, step 3: when Agent Mode is OFF and the user asks for an action,
reply with guidance instead of attempting a tool call.

No MCP tools exist yet (point 8 is deferred), so this heuristic is a
placeholder — the entry point (guard_action_when_off) is what the rest of
the app calls, so swapping the heuristic for a real tool-intent classifier
later touches only this file.
"""

import re

GUIDANCE_MESSAGE = (
    "I can walk you through it, or turn on Agent Mode and I'll do it for you — "
    "want me to switch it on?"
)

_ACTION_VERBS = (
    "send",
    "create",
    "delete",
    "remove",
    "open",
    "run",
    "book",
    "schedule",
    "update",
    "install",
    "download",
    "upload",
    "search for",
    "find and",
    "click",
    "navigate",
    "buy",
    "cancel",
    "set up",
)
_ACTION_INTENT_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(verb) for verb in _ACTION_VERBS) + r")\b", re.IGNORECASE
)


def looks_like_action_request(user_text: str) -> bool:
    return bool(_ACTION_INTENT_PATTERN.search(user_text))


def guard_action_when_off(agent_mode_enabled: bool, user_text: str) -> str | None:
    """Returns the guidance message to show the user instead of running the
    agent, or None if the message should proceed through the normal graph."""
    if agent_mode_enabled:
        return None
    if looks_like_action_request(user_text):
        return GUIDANCE_MESSAGE
    return None
