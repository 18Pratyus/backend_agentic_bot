"""The chat/tool loop in agent/graph.py, driven by a scripted fake model.

No real LLM and no real browser: this checks the GRAPH's behaviour — that tools
are only reachable when bound, that results are fed back, and that the loop ends.
"""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from agent.graph import build_chat_graph
from agent.nodes import build_tool_node, should_use_tools


class OpenUrlArgs(BaseModel):
    url: str = Field(..., description="Address to open")


def make_tool(calls: list, name="open_url", result="Opened: https://example.com"):
    """A tool that records every invocation so the test can assert on it."""

    def _call(**kwargs):
        calls.append((name, kwargs))
        return result

    return StructuredTool.from_function(
        func=_call, name=name, description="Open a page", args_schema=OpenUrlArgs
    )


class ScriptedModel(GenericFakeChatModel):
    """Replays a fixed list of AI messages, one per invoke."""

    def bind_tools(self, tools, **kwargs):
        # The real providers return a bound copy; for the graph's purposes the
        # scripted replies are what matter, so binding is a no-op here.
        return self


def scripted(messages):
    return ScriptedModel(messages=iter(messages))


TOOL_CALL = {"name": "open_url", "args": {"url": "example.com"}, "id": "call-1"}


def test_no_tools_uses_plain_chat_graph():
    """Agent Mode OFF: one node, one reply, nothing to call."""
    graph = build_chat_graph(scripted([AIMessage(content="Hello")]), InMemorySaver())
    result = graph.invoke(
        {"messages": [HumanMessage(content="hi")]},
        config={"configurable": {"thread_id": "t1"}},
    )
    assert result["messages"][-1].content == "Hello"


def test_tool_is_called_and_result_fed_back():
    calls = []
    tool = make_tool(calls)
    model = scripted([
        AIMessage(content="", tool_calls=[TOOL_CALL]),
        AIMessage(content="Done — the page is open."),
    ])

    graph = build_chat_graph(model, InMemorySaver(), [tool])
    result = graph.invoke(
        {"messages": [HumanMessage(content="open example.com")]},
        config={"configurable": {"thread_id": "t2"}},
    )

    assert calls == [("open_url", {"url": "example.com"})]
    assert result["messages"][-1].content == "Done — the page is open."

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "Opened" in tool_messages[0].content


def test_loop_ends_when_model_stops_calling_tools():
    calls = []
    model = scripted([
        AIMessage(content="", tool_calls=[TOOL_CALL]),
        AIMessage(content="", tool_calls=[{**TOOL_CALL, "id": "call-2"}]),
        AIMessage(content="Finished."),
    ])

    graph = build_chat_graph(model, InMemorySaver(), [make_tool(calls)])
    result = graph.invoke(
        {"messages": [HumanMessage(content="go")]},
        config={"configurable": {"thread_id": "t3"}},
    )

    assert len(calls) == 2
    assert result["messages"][-1].content == "Finished."


def test_unknown_tool_reports_back_instead_of_crashing():
    """Happens when the user switches a tool off mid-conversation."""
    node = build_tool_node([make_tool([])])
    state = {"messages": [AIMessage(
        content="",
        tool_calls=[{"name": "deleted_tool", "args": {}, "id": "call-9"}],
    )]}

    out = node(state)
    message = out["messages"][0]
    assert isinstance(message, ToolMessage)
    assert "not available" in message.content
    assert "open_url" in message.content, "should list what IS available"


def test_tool_exception_becomes_a_tool_message():
    """A raised exception must not abandon the user's whole turn."""

    def _boom(**_kwargs):
        raise RuntimeError("browser died")

    exploding = StructuredTool.from_function(
        func=_boom, name="open_url", description="x", args_schema=OpenUrlArgs
    )
    node = build_tool_node([exploding])
    out = node({"messages": [AIMessage(content="", tool_calls=[TOOL_CALL])]})

    message = out["messages"][0]
    assert isinstance(message, ToolMessage)
    assert "browser died" in message.content


def test_router_sends_tool_calls_to_tools():
    assert should_use_tools(
        {"messages": [AIMessage(content="", tool_calls=[TOOL_CALL])]}
    ) == "tools"


def test_router_ends_on_a_plain_reply():
    assert should_use_tools({"messages": [AIMessage(content="hi")]}) == "end"


def test_every_tool_call_gets_a_result():
    """Two calls in one AI message must produce two ToolMessages, matched by id —
    a provider will reject the next request if any call is left unanswered."""
    calls = []
    node = build_tool_node([make_tool(calls)])
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "open_url", "args": {"url": "a.com"}, "id": "c1"},
        {"name": "open_url", "args": {"url": "b.com"}, "id": "c2"},
    ])]}

    out = node(state)
    assert [m.tool_call_id for m in out["messages"]] == ["c1", "c2"]
    assert len(calls) == 2
