"""Confirms the LangGraph wiring itself works end-to-end (state in -> chat
node -> state out) before business_logic/messaging builds on top of it.
Uses InMemorySaver, not the real checkpoint sqlite file."""

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.graph import build_chat_graph


def test_chat_graph_returns_ai_response_and_persists_by_thread_id():
    fake_model = FakeListChatModel(responses=["Hello! How can I help?"])
    graph = build_chat_graph(fake_model, InMemorySaver())

    result = graph.invoke(
        {"messages": [HumanMessage(content="hi")]},
        config={"configurable": {"thread_id": "conversation-abc"}},
    )

    assert result["messages"][-1].content == "Hello! How can I help?"


def test_chat_graph_checkpoints_are_scoped_per_thread_id():
    fake_model = FakeListChatModel(responses=["first reply", "second reply"])
    checkpointer = InMemorySaver()
    graph = build_chat_graph(fake_model, checkpointer)

    graph.invoke(
        {"messages": [HumanMessage(content="hi from thread A")]},
        config={"configurable": {"thread_id": "thread-a"}},
    )
    graph.invoke(
        {"messages": [HumanMessage(content="hi from thread B")]},
        config={"configurable": {"thread_id": "thread-b"}},
    )

    state_a = graph.get_state({"configurable": {"thread_id": "thread-a"}})
    state_b = graph.get_state({"configurable": {"thread_id": "thread-b"}})

    assert len(state_a.values["messages"]) == 2
    assert len(state_b.values["messages"]) == 2
    assert state_a.values["messages"][0].content == "hi from thread A"
    assert state_b.values["messages"][0].content == "hi from thread B"
