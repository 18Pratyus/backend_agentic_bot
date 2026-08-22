"""Secrets must not reach mcp_tool_calls.

These tests exist because the failure they guard against is silent: a password
written to the audit table looks exactly like a successful, well-logged call.
"""

from business_logic.mcp.redact_tool_io import (
    MASK,
    REDACTED,
    redact_arguments,
    summarize_result,
)

PASSWORD_REPLY = f"Typed into #3 ('Password'). Field now contains: {MASK * 8}"
PLAIN_REPLY = "Typed into #1 ('Username'). Field now contains: 'ada'"


def test_password_field_is_redacted():
    args = {"element_id": 3, "text": "hunter2secret"}
    safe = redact_arguments("type_into_element", args, PASSWORD_REPLY)
    assert safe["text"] == REDACTED
    assert "hunter2secret" not in str(safe)


def test_normal_field_text_is_kept():
    """Redacting everything would destroy the audit trail for ordinary input."""
    args = {"element_id": 1, "text": "ada"}
    safe = redact_arguments("type_into_element", args, PLAIN_REPLY)
    assert safe["text"] == "ada"


def test_failed_call_redacts_on_the_safe_side():
    """With no reply we cannot tell whether it was a password, so assume it was."""
    args = {"element_id": 3, "text": "hunter2secret"}
    safe = redact_arguments("type_into_element", args, None)
    assert safe["text"] == REDACTED


def test_non_text_arguments_are_untouched():
    args = {"element_id": 3, "text": "hunter2secret"}
    safe = redact_arguments("type_into_element", args, PASSWORD_REPLY)
    assert safe["element_id"] == 3


def test_sensitive_argument_names_always_redacted():
    """Belt and braces for any future tool taking a credential directly."""
    for key in ("password", "secret", "token", "api_key", "credential"):
        safe = redact_arguments("some_future_tool", {key: "value"}, "ok")
        assert safe[key] == REDACTED, f"{key} was not redacted"


def test_sensitive_names_are_case_insensitive():
    safe = redact_arguments("some_future_tool", {"API_KEY": "abc"}, "ok")
    assert safe["API_KEY"] == REDACTED


def test_other_tools_text_is_not_touched():
    """Only type_into_element carries typed page input."""
    safe = redact_arguments("read_page_text", {"contains": "welcome"}, PASSWORD_REPLY)
    assert safe["contains"] == "welcome"


def test_original_arguments_are_not_mutated():
    args = {"element_id": 3, "text": "hunter2secret"}
    redact_arguments("type_into_element", args, PASSWORD_REPLY)
    assert args["text"] == "hunter2secret", "caller's dict was mutated"


def test_empty_arguments():
    assert redact_arguments("open_url", {}, "ok") == {}
    assert redact_arguments("open_url", None, "ok") == {}


def test_summarize_result_truncates_long_output():
    long_text = "x" * 5000
    out = summarize_result(long_text, limit=100)
    assert len(out) < 200
    assert "truncated" in out


def test_summarize_result_keeps_short_output():
    assert summarize_result("all good", limit=100) == "all good"


def test_summarize_result_handles_none():
    assert summarize_result(None) is None
