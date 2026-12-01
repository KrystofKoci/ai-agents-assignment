"""Task 3: the LangGraph workflow, with real MCP tools and a scripted fake LLM."""

import asyncio
import json

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from agent import config
from agent.graph import REVIEW_FEEDBACK_PREFIX, build_graph, final_answer, message_text
from agent.mcp_tools import mcp_tools
from data.init_db import init_db
from fake_openai import FakeOpenAI, text, tool_call

WON_SQL = "SELECT COUNT(*) AS n FROM leads WHERE status = 'won'"


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LEADS_DB_PATH", tmp_path / "leads.db")
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path / "workspace")
    init_db(config.LEADS_DB_PATH)


def _structured_output_fields(request):
    """Property names of the JSON schema the LLM was asked to answer in (structured output)."""
    response_format = request.get("response_format") or {}
    return response_format.get("json_schema", {}).get("schema", {}).get("properties", {})


def is_router(request):
    return "route" in _structured_output_fields(request)


def is_reviewer(request):
    return "approved" in _structured_output_fields(request)


def fake_llm(fake):
    return ChatOpenAI(model="fake", api_key="fake", base_url=fake.url, temperature=0, max_retries=0)


def run_turns(model, *questions):
    """Run the questions as one conversation; return (final state values, requests seen by the LLM)."""

    async def conversation():
        with FakeOpenAI(model) as fake:
            llm = fake_llm(fake)
            async with mcp_tools() as tools:
                graph = build_graph(llm, tools, checkpointer=InMemorySaver())
                run_config = {"configurable": {"thread_id": "test"}}
                for question in questions:
                    state = await graph.ainvoke({"messages": [HumanMessage(question)]}, run_config)
        return state, fake.requests

    return asyncio.run(conversation())


def node_trace(model, question):
    async def trace():
        with FakeOpenAI(model) as fake:
            llm = fake_llm(fake)
            async with mcp_tools() as tools:
                graph = build_graph(llm, tools)
                return [
                    node
                    async for chunk in graph.astream({"messages": [HumanMessage(question)]}, stream_mode="updates")
                    for node in chunk
                ]

    return asyncio.run(trace())


def grounded_model(request):
    """Routes to tools, queries the database once, answers from the result; the reviewer approves."""
    if is_router(request):
        return text('{"route": "tools"}')
    if is_reviewer(request):
        return text('{"approved": true, "feedback": ""}')
    last = request["messages"][-1]
    if last["role"] == "tool":
        return text(f"There are {json.loads(last['content'])['rows'][0]['n']} won leads.")
    return tool_call("query_database", sql=WON_SQL)


def test_tool_path_router_agent_tools_reviewer():
    assert node_trace(grounded_model, "How many leads are won?") == ["router", "agent", "tools", "agent", "reviewer"]


def test_answer_comes_from_the_database_via_mcp():
    state, requests = run_turns(grounded_model, "How many leads are won?")

    assert final_answer(state["messages"]) == "There are 2 won leads."
    assert state["route"] == "tools" and state["review_verdict"] == "approved"
    tool_message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert tool_message.name == "query_database" and json.loads(message_text(tool_message))["rows"] == [{"n": 2}]

    agent_request = next(r for r in requests if r.get("tools"))
    assert len(agent_request["tools"]) == 7  # all MCP tools were offered to the LLM
    reviewer_request = next(r for r in requests if is_reviewer(r))
    review_input = reviewer_request["messages"][-1]["content"]
    assert "How many leads are won?" in review_input and '"n": 2' in review_input and "2 won leads" in review_input


def test_direct_path_skips_tools_and_reviewer():
    def model(request):
        if is_router(request):
            return text('{"route": "direct"}')
        assert not request.get("tools")
        return text("Hi! I can help with your leads.")

    assert node_trace(model, "Hello") == ["router", "direct_answer"]
    state, requests = run_turns(model, "Hello")
    assert final_answer(state["messages"]) == "Hi! I can help with your leads."
    assert len(requests) == 2


def test_reviewer_rejection_sends_the_draft_back_once():
    reviews = iter(['{"approved": false, "feedback": "The count is wrong."}', '{"approved": true, "feedback": ""}'])

    def model(request):
        if is_router(request):
            return text('{"route": "tools"}')
        if is_reviewer(request):
            return text(next(reviews))
        last = request["messages"][-1]
        if last["role"] == "tool":
            return text("There are 5 won leads.")  # wrong on purpose
        if last["role"] == "user" and last["content"].startswith(REVIEW_FEEDBACK_PREFIX):
            return text("Correction: there are 2 won leads.")
        return tool_call("query_database", sql=WON_SQL)

    state, _ = run_turns(model, "How many leads are won?")
    assert final_answer(state["messages"]) == "Correction: there are 2 won leads."
    assert state["review_attempts"] == 1 and state["review_verdict"] == "approved"
    assert any("The count is wrong." in str(m.content) for m in state["messages"] if isinstance(m, HumanMessage))


def test_reviewer_cannot_loop_forever():
    def model(request):
        if is_router(request):
            return text('{"route": "tools"}')
        if is_reviewer(request):
            return text('{"approved": false, "feedback": "Still wrong."}')
        return text("Some answer.")

    state, requests = run_turns(model, "How many leads are won?")
    assert state["review_attempts"] == config.MAX_REVIEW_RETRIES and state["review_verdict"] == "rejected"
    assert sum(is_reviewer(r) for r in requests) == config.MAX_REVIEW_RETRIES + 1
    assert final_answer(state["messages"]) == "Some answer."


def test_tool_loop_is_capped():
    def model(request):
        if is_router(request):
            return text('{"route": "tools"}')
        if is_reviewer(request):
            return text('{"approved": true, "feedback": ""}')
        if request.get("tools"):
            return tool_call("calculate", expression="1 + 1")  # never stops on its own
        return text("Best answer I can give.")

    state, requests = run_turns(model, "Loop forever")
    assert sum(isinstance(m, ToolMessage) for m in state["messages"]) == config.MAX_TOOL_ROUNDS
    assert final_answer(state["messages"]) == "Best answer I can give."
    final_request = [r for r in requests if not is_router(r) and not is_reviewer(r)][-1]
    assert not final_request.get("tools")  # the last call is made without tools


def test_malformed_router_and_reviewer_output_does_not_break_the_turn():
    def model(request):
        if is_router(request) or is_reviewer(request):
            return text("this is not JSON")
        last = request["messages"][-1]
        if last["role"] == "tool":
            return text("Two.")
        return tool_call("query_database", sql=WON_SQL)

    state, _ = run_turns(model, "How many leads are won?")
    assert state["route"] == "tools" and state["review_verdict"] == "skipped"
    assert final_answer(state["messages"]) == "Two."


def test_failed_tool_call_is_reported_to_the_llm_so_it_can_retry():
    def model(request):
        if is_router(request):
            return text('{"route": "tools"}')
        if is_reviewer(request):
            return text('{"approved": true, "feedback": ""}')
        tool_messages = [m for m in request["messages"] if m["role"] == "tool"]
        if not tool_messages:
            return tool_call("query_database", sql="SELECT COUNT(*) AS n FROM lead WHERE status = 'won'")  # typo
        if tool_messages[-1]["content"].strip().startswith("Error:"):
            return tool_call("query_database", sql=WON_SQL)
        return text("There are 2 won leads.")

    state, _ = run_turns(model, "How many leads are won?")
    contents = [message_text(m) for m in state["messages"] if isinstance(m, ToolMessage)]
    assert contents[0].startswith("Error: no such table") and json.loads(contents[1])["rows"] == [{"n": 2}]
    assert final_answer(state["messages"]) == "There are 2 won leads."


def test_memory_and_per_turn_counters_across_turns():
    def model(request):
        if is_router(request):
            return text('{"route": "tools"}')
        if is_reviewer(request):
            return text('{"approved": true, "feedback": ""}')
        last = request["messages"][-1]
        if last["role"] == "tool":
            return text("Answer from tools.")
        return tool_call("calculate", expression="1 + 1")

    state, requests = run_turns(model, "First question", "Second question")
    assert [m.content for m in state["messages"] if isinstance(m, HumanMessage)] == ["First question", "Second question"]
    assert state["tool_rounds"] == 1  # reset at the start of the second turn
    second_turn_agent = [r for r in requests if r.get("tools")][-1]
    assert "First question" in json.dumps(second_turn_agent["messages"])  # history is kept
    # The reviewer only sees the current turn.
    assert "First question" not in [r for r in requests if is_reviewer(r)][-1]["messages"][-1]["content"]


def test_agent_can_write_a_file_through_mcp():
    def model(request):
        if is_router(request):
            return text('{"route": "tools"}')
        if is_reviewer(request):
            return text('{"approved": true, "feedback": ""}')
        if request["messages"][-1]["role"] == "tool":
            return text("Saved to summary.md.")
        return tool_call("write_file", filename="summary.md", content="2 won leads")

    run_turns(model, "Save a summary")
    assert (config.WORKSPACE_DIR / "summary.md").read_text() == "2 won leads"
