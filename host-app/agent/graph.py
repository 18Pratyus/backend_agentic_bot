from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.nodes import build_chat_node, build_tool_node, should_use_tools
from agent.state import ChatState


def build_chat_graph(
    chat_model: BaseChatModel,
    checkpointer: BaseCheckpointSaver,
    tools: list[BaseTool] | None = None,
) -> CompiledStateGraph:
    """Build the agent graph.

    With no tools (Agent Mode OFF) this is the original single-node chat graph.
    With tools it becomes a chat/tool loop: the model may call tools, their
    results are fed back, and it runs again until it answers without calling
    another one.
    """
    if not tools:
        graph = StateGraph(ChatState)
        graph.add_node("chat", build_chat_node(chat_model))
        graph.add_edge(START, "chat")
        graph.add_edge("chat", END)
        return graph.compile(checkpointer=checkpointer)

    graph = StateGraph(ChatState)
    graph.add_node("chat", build_chat_node(chat_model.bind_tools(tools)))
    graph.add_node("tools", build_tool_node(tools))
    graph.add_edge(START, "chat")
    graph.add_conditional_edges("chat", should_use_tools, {"tools": "tools", "end": END})
    # Back to the model with the tool results, so it can decide what to do next.
    # This is the loop that lets one request become "open the page, read it,
    # fill the form, submit, check it worked".
    graph.add_edge("tools", "chat")
    return graph.compile(checkpointer=checkpointer)
