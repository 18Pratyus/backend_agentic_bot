"""Graph nodes.

Two shapes exist, chosen per turn in graph.py:

  Agent Mode OFF  chat_node only — the model answers, and has no tools bound, so
                  it cannot act on the world even if it wanted to.
  Agent Mode ON   chat_node with tools bound, plus tool_node to run whatever it
                  calls, looping until the model stops asking for tools.

The gate is that tools are simply ABSENT from the model when Agent Mode is off.
That is stronger than refusing calls afterwards: there is nothing to refuse.
"""

import logging
from collections.abc import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool

from agent.state import ChatState

log = logging.getLogger(__name__)


def build_chat_node(chat_model: BaseChatModel) -> Callable[[ChatState], dict]:
    def chat_node(state: ChatState) -> dict:
        response = chat_model.invoke(state["messages"])
        return {"messages": [response]}

    return chat_node


def build_tool_node(tools: list[BaseTool]) -> Callable[[ChatState], dict]:
    """Run every tool call in the latest AI message and return their results.

    Written by hand rather than using langgraph.prebuilt.ToolNode, which is
    broken in the installed version (langgraph 1.0.1 against
    langgraph-prebuilt 1.0.13 raises ImportError on langgraph.runtime).
    Upgrading langgraph to fix it would disturb the working checkpointer, so
    this stays a local ~20 lines instead.
    """
    by_name = {tool.name: tool for tool in tools}

    def tool_node(state: ChatState) -> dict:
        last = state["messages"][-1]
        results = []

        for call in getattr(last, "tool_calls", []) or []:
            name = call["name"]
            tool = by_name.get(name)

            if tool is None:
                # The model asked for something that is not bound — usually a
                # tool the user switched off mid-conversation. Say so as a tool
                # result so the model can choose differently.
                content = (f"Tool {name!r} is not available. "
                           f"Available tools: {', '.join(sorted(by_name)) or 'none'}.")
            else:
                try:
                    content = tool.invoke(call["args"])
                except Exception as exc:
                    # execute_tool already turns browser failures into text, so
                    # reaching here means something unexpected. Still returned as
                    # a tool result: the model can retry or explain, where a
                    # raised exception would abandon the user's whole turn.
                    log.exception("tool %s raised", name)
                    content = f"Tool {name!r} failed unexpectedly: {exc}"

            results.append(
                ToolMessage(content=str(content), tool_call_id=call["id"], name=name)
            )

        return {"messages": results}

    return tool_node


def should_use_tools(state: ChatState) -> str:
    """Route to the tool node when the model asked for a tool, else finish."""
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "end"
