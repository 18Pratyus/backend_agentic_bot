"""The knowledge base as a capability the model is granted or denied.

There is no intent classifier to test, because there isn't one: the model
decides whether a question calls for the user's documents. What IS tested here
is the part that must never depend on the model's judgement —

  with the switch OFF, no tool exists that can read the documents
  with the switch ON, the tool that exists cannot be pointed at another user
  what the UI reports is what the model actually did

The model's judgement itself is exercised live, not here: a unit test asserting
that a particular sentence makes a particular LLM call a tool is testing the
provider, and would fail on a model upgrade that changed nothing that matters.
"""

import uuid

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import business_logic.messaging.run_agent_turn as run_agent_turn_module
from business_logic.conversation.create_conversation import create_conversation
from business_logic.messaging.send_message import send_message
from business_logic.rag.build_rag_tool import (
    ACCESS_REQUEST_TOOL_NAME,
    SEARCH_TOOL_NAME,
    build_knowledge_base_tool,
)
from business_logic.rag.create_rag_job import create_rag_job
from business_logic.rag.rag_agent_registry import register_agent
from llm.prompts import knowledge_base_prompt


class ScriptedModel(GenericFakeChatModel):
    """Replays a fixed list of AI messages, one per invoke.

    Same shape as test_agent_tool_loop.py's: the stock fakes do not implement
    bind_tools, and a knowledge-base tool is bound on every turn where the user
    has documents.
    """

    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*messages):
    return ScriptedModel(messages=iter(messages))


def _give_user_a_knowledge_base(db, user_id, namespace="tester_namespace"):
    job = create_rag_job(
        db,
        rag_job_id=str(uuid.uuid4()),
        user_id=user_id,
        conversation_id=None,
        namespace=namespace,
        source_type="pasted_text",
        source_path="/tmp/x.txt",
        source_filename="notes.txt",
        char_count=5_000,
        word_count=900,
        chunk_size=None,
        chunk_overlap=None,
    ).job
    return register_agent(db, job=job, username="tester", vectors_added=12)


# --- the gate ---------------------------------------------------------------

def test_no_knowledge_base_means_no_tool_either_way(db_session, seed_user):
    """A model shown a tool will eventually try it. A user with no documents
    must never see their assistant announce that it searched nothing."""
    assert build_knowledge_base_tool(db_session, seed_user, enabled=True) is None
    assert build_knowledge_base_tool(db_session, seed_user, enabled=False) is None


def test_switch_off_binds_no_tool_that_can_read(db_session, seed_user):
    """THE guardrail. Not "the model is told not to" — there is no tool that
    could, so there is nothing to talk it into."""
    _give_user_a_knowledge_base(db_session, seed_user)
    tool = build_knowledge_base_tool(db_session, seed_user, enabled=False)

    assert tool.name == ACCESS_REQUEST_TOOL_NAME
    assert tool.name != SEARCH_TOOL_NAME


def test_switch_on_binds_the_search_tool(db_session, seed_user):
    _give_user_a_knowledge_base(db_session, seed_user)
    tool = build_knowledge_base_tool(db_session, seed_user, enabled=True)

    assert tool.name == SEARCH_TOOL_NAME


def test_the_access_request_tool_cannot_return_document_content(db_session, seed_user):
    """It takes no namespace and makes no client call, so no amount of
    persuasion aimed at the model turns it into a read."""
    _give_user_a_knowledge_base(db_session, seed_user)
    tool = build_knowledge_base_tool(db_session, seed_user, enabled=False)

    reply = tool.invoke({"topic": "their age"})

    assert "namespace" not in set(tool.args_schema.model_fields)
    # What comes back is instructions for asking, not passages.
    assert "permission" in reply.lower() or "switch" in reply.lower()
    assert "their age" in reply


def test_the_access_request_offers_both_ways_out(db_session, seed_user):
    """The user must be able to say "no, here's the answer" as easily as yes —
    otherwise the only path forward is granting access."""
    _give_user_a_knowledge_base(db_session, seed_user)
    reply = build_knowledge_base_tool(
        db_session, seed_user, enabled=False
    ).invoke({"topic": "the hotel limit"})

    assert "My documents" in reply          # how to say yes
    assert "tell you" in reply              # how to say no


def test_the_model_cannot_choose_a_namespace(db_session, seed_user):
    """The namespace is the entire boundary between one user's private
    documents and another's. A value the model can write is a value a prompt
    can influence, so it is closed over rather than offered as an argument."""
    _give_user_a_knowledge_base(db_session, seed_user)
    tool = build_knowledge_base_tool(db_session, seed_user, enabled=True)

    assert set(tool.args_schema.model_fields) == {"question", "top_k"}


# --- the prompts, which no longer gate anything -----------------------------

def test_neither_prompt_tries_to_gate_access():
    """Gating moved into which tool is bound. If it creeps back into the prompt
    the two would be able to disagree, and the prompt would lose."""
    locked = knowledge_base_prompt(enabled=False, tool_name=ACCESS_REQUEST_TOOL_NAME)

    assert ACCESS_REQUEST_TOOL_NAME in locked
    assert SEARCH_TOOL_NAME not in locked
    # It states a fact about capability, rather than issuing a rule to obey.
    assert "cannot read them" in locked


def test_the_enabled_prompt_forbids_filling_gaps_from_general_knowledge():
    enabled = knowledge_base_prompt(enabled=True, tool_name=SEARCH_TOOL_NAME)
    assert "do not cover" in enabled.lower()


# --- what gets reported -----------------------------------------------------

def test_an_ordinary_answer_reports_neither_flag(db_session, seed_user, monkeypatch):
    _give_user_a_knowledge_base(db_session, seed_user)
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)

    monkeypatch.setattr(
        run_agent_turn_module, "get_chat_model",
        lambda _p: scripted(AIMessage(content="Paris.")),
    )

    result = send_message(
        db_session, seed_user, conversation.conversation_id,
        "what is the capital of France?", agent_mode_enabled=False,
    )
    assert result.used_knowledge_base is False
    assert result.knowledge_base_access_requested is False
    assert result.assistant_message.content == "Paris."


def test_a_search_is_reported_as_used(db_session, seed_user, monkeypatch):
    _give_user_a_knowledge_base(db_session, seed_user)
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)

    monkeypatch.setattr(
        run_agent_turn_module, "get_chat_model",
        lambda _p: scripted(
            AIMessage(content="", tool_calls=[{
                "name": SEARCH_TOOL_NAME,
                "args": {"question": "hotel spend", "top_k": 5},
                "id": "call-1",
            }]),
            AIMessage(content="Your policy caps hotels at 180 euros."),
        ),
    )
    monkeypatch.setattr(
        "business_logic.rag.build_rag_tool._call_search",
        lambda namespace, question, top_k: "[1] score 0.9 — Hotels capped at 180 euros.",
    )

    result = send_message(
        db_session, seed_user, conversation.conversation_id,
        "what does my travel policy say about hotels?", agent_mode_enabled=False,
        use_rag=True,
    )

    assert result.used_knowledge_base is True
    assert result.knowledge_base_access_requested is False
    assert "180 euros" in result.assistant_message.content


def test_an_access_request_is_reported_but_nothing_was_read(
    db_session, seed_user, monkeypatch
):
    """The switch-off path end to end: the model asks, the user is told how to
    grant it, and no passage ever reaches the conversation."""
    _give_user_a_knowledge_base(db_session, seed_user)
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)

    monkeypatch.setattr(
        run_agent_turn_module, "get_chat_model",
        lambda _p: scripted(
            AIMessage(content="", tool_calls=[{
                "name": ACCESS_REQUEST_TOOL_NAME,
                "args": {"topic": "their age"},
                "id": "call-1",
            }]),
            AIMessage(content="Were you asking about your uploaded documents? "
                              "I'd need 'My documents' switched on to look."),
        ),
    )

    result = send_message(
        db_session, seed_user, conversation.conversation_id,
        "who is pratyus?", agent_mode_enabled=False, use_rag=False,
    )

    assert result.knowledge_base_access_requested is True
    assert result.used_knowledge_base is False


def test_a_user_without_documents_gets_an_ordinary_turn(db_session, seed_user, monkeypatch):
    """No agent, no tool, no system prompt — the chat path is untouched for
    everyone who has never used Self-RAG."""
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    monkeypatch.setattr(
        run_agent_turn_module, "get_chat_model",
        lambda _p: scripted(AIMessage(content="Hello!")),
    )

    result = send_message(
        db_session, seed_user, conversation.conversation_id, "hi",
        agent_mode_enabled=False,
    )
    assert result.used_knowledge_base is False
    assert result.assistant_message.content == "Hello!"
