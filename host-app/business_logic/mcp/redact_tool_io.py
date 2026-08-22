"""Strip secrets out of tool arguments before they are written to the audit log.

The problem is specific and unavoidable: the whole point of this feature is
"log into this site for me", so a real password arrives as an ordinary string
argument to type_into_element. The MCP server already masks it in what it says
BACK, but the arguments the agent sent are what land in mcp_tool_calls, and
those are plaintext.

How a password is recognised: the server, which knows the DOM type of the field
it typed into, masks the value in its own reply. So a reply containing the mask
character is the server telling us "that was a password field". That keeps the
knowledge where it belongs (the only layer that can actually see the field type)
without inventing a side channel for it.

The consequence, stated plainly: if a call FAILS before the server reports back,
there is no reply to inspect, so the argument is redacted anyway. Losing audit
detail on a failed keystroke is a much cheaper mistake than storing a password.
"""

MASK = "•"
REDACTED = "<redacted>"

# Only this tool receives free text typed into a page. Everything else takes ids,
# labels and booleans, none of which can carry a credential.
_TEXT_BEARING_TOOLS = {"type_into_element"}

# Argument names that should never be stored regardless of which tool they reach,
# in case a future tool takes one of these directly.
_ALWAYS_REDACT = {"password", "secret", "token", "api_key", "credential"}


def redact_arguments(tool_name: str, arguments: dict, result_text: str | None) -> dict:
    """Return a copy of `arguments` safe to persist.

    `result_text` is what the tool replied, used to detect that the value it
    received was a password. Pass None when the call failed or returned nothing —
    text-bearing arguments are then redacted on the safe side.
    """
    if not arguments:
        return {}

    safe = dict(arguments)

    for key in list(safe):
        if key.lower() in _ALWAYS_REDACT:
            safe[key] = REDACTED

    if tool_name in _TEXT_BEARING_TOOLS and "text" in safe:
        if result_text is None or MASK in result_text:
            safe["text"] = REDACTED

    return safe


def summarize_result(result_text: str | None, limit: int = 4000) -> str | None:
    """Trim a tool reply down to something reasonable to store.

    observe_page can return a long element listing, and a full page of text from
    read_page_text is longer still. The audit log wants evidence of what
    happened, not a verbatim copy of every page the agent ever looked at.
    """
    if result_text is None:
        return None
    if len(result_text) <= limit:
        return result_text
    return f"{result_text[:limit]}\n[truncated {len(result_text) - limit} characters]"
