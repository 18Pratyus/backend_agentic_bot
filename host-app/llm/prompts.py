"""System prompts, kept as data in one file rather than inline strings.

What is deliberately NOT here: anything that gates access. Whether the model may
read the user's documents is decided by which tool gets bound
(business_logic/rag/build_rag_tool.py), because a prompt is advice and a missing
tool is a fact. These prompts only describe how to USE what the model was given.
"""

# --- Self-RAG (point 9) -----------------------------------------------------
#
# One variant per bound tool. Neither says "you may" or "you may not" — by the
# time the model reads one of these, that has already been settled in code.

KNOWLEDGE_BASE_ENABLED = """The user has uploaded their own documents, and you can search them with the {tool} tool.

Use it whenever their documents might hold the answer. When you do:
- Answer from the passages it returns. Quote or closely paraphrase them.
- Say which passage an answer came from.
- If the passages do not cover the question, say so plainly rather than filling the gap from general knowledge. The user needs to be able to trust that an answer came from their material.

For questions their documents clearly have nothing to do with, just answer normally."""


KNOWLEDGE_BASE_LOCKED = """The user has uploaded their own documents, but you cannot read them right now — they have not switched access on.

You have no tool that can read them, so do not claim or imply you have looked at anything.

If a question seems like it might be answered by their documents, use the {tool} tool to ask their permission first. Otherwise answer normally from your general knowledge."""


def knowledge_base_prompt(*, enabled: bool, tool_name: str) -> str:
    template = KNOWLEDGE_BASE_ENABLED if enabled else KNOWLEDGE_BASE_LOCKED
    return template.format(tool=tool_name)
