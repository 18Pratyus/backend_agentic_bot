"""Approximate token counting for context-window bookkeeping (the circular %
UI, and compaction's auto-trigger). Uses tiktoken's cl100k_base encoding as a
consistent stand-in across providers — Ollama and Gemini each tokenize
slightly differently, so this is a tracking approximation, not an exact
per-provider count.
"""

import tiktoken

_encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoding.encode(text))
