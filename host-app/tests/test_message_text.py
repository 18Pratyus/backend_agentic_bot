"""Reading a model's reply out of whatever shape its provider returns.

Worth its own file because the failure mode is not an exception. A bare str()
on a block list succeeds and produces the Python repr, which then gets stored
as the assistant's message, shown to the user, and fed back as history — the
app keeps working while the conversation fills with debug output.
"""

from llm.message_text import message_text


def test_a_plain_string_is_returned_unchanged():
    assert message_text("The capital of France is Paris.") == "The capital of France is Paris."


def test_text_blocks_are_joined():
    assert message_text([
        {"type": "text", "text": "Hotels are capped at "},
        {"type": "text", "text": "180 euros."},
    ]) == "Hotels are capped at 180 euros."


def test_reasoning_and_signature_blocks_are_dropped():
    """The model's working is not its answer, and thought signatures are
    protocol plumbing. Neither belongs in a message a person reads."""
    text = message_text([
        {"type": "reasoning", "reasoning": "The user is asking about hotels..."},
        {"type": "text", "text": "180 euros per night."},
        {"type": "thought_signature", "signature": "El4KXAER..."},
    ])
    assert text == "180 euros per night."


def test_the_signature_extras_gemini_attaches_do_not_leak():
    """The exact shape gemini-3.5 returns: a text block carrying an opaque
    signature alongside it. Only the words come out."""
    text = message_text([
        {"type": "text", "text": "Paris.", "extras": {"signature": "El4KXAERTTIPPdv552"}}
    ])
    assert text == "Paris."
    assert "signature" not in text


def test_object_blocks_work_as_well_as_dicts():
    class Block:
        def __init__(self, type_, text):
            self.type = type_
            self.text = text

    assert message_text([Block("text", "Hello"), Block("reasoning", "hmm")]) == "Hello"


def test_empty_and_missing_content():
    assert message_text(None) == ""
    assert message_text("") == ""
    assert message_text([]) == ""


def test_bare_strings_inside_a_list_are_kept():
    assert message_text(["one ", "two"]) == "one two"
