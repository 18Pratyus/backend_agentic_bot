"""Get the plain text out of a model reply, whatever shape it arrives in.

A message's `content` is not reliably a string. Older providers return one;
current ones return a list of typed blocks — text alongside reasoning traces,
thought signatures and tool-call parts. Both shapes reach this app, because the
provider is switchable at runtime (Ollama or Gemini) and their SDKs move
independently.

The failure this prevents is not a crash, which is why it is worth a file. A
bare str() on a block list succeeds and yields the Python repr —

    [{'type': 'text', 'text': 'Paris.', 'extras': {'signature': 'El4KXAER...'}}]

— which is then stored as the assistant's message, shown to the user, counted
for tokens and fed back as history on the next turn. Everything keeps working;
the conversation just fills with debug output. Reading text out explicitly is
the only way that stays fixed.
"""

from typing import Any

# The block kinds that carry words meant for the user. Reasoning and
# thought-signature blocks are deliberately excluded: they are the model's
# working, not its answer, and showing them would leak internal traces into a
# conversation the user reads.
_TEXT_BLOCK_TYPES = ("text", "output_text")


def message_text(content: Any) -> str:
    """The user-facing text of a message's content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_block_text(block) for block in content)
    # An unexpected shape is still better rendered than dropped — but it should
    # not be silently trusted to be text either, so it goes through str() as a
    # last resort rather than being assumed.
    return str(content)


def _block_text(block: Any) -> str:
    if isinstance(block, str):
        return block
    if isinstance(block, dict):
        if block.get("type") in _TEXT_BLOCK_TYPES:
            return str(block.get("text", ""))
        return ""
    # Some SDKs hand back objects rather than dicts for the same blocks.
    if getattr(block, "type", None) in _TEXT_BLOCK_TYPES:
        return str(getattr(block, "text", ""))
    return ""
