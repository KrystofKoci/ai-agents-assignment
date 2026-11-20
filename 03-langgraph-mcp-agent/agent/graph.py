"""Custom LangGraph workflow: router -> (direct answer | agent <-> tools -> reviewer).

    START
      |
    router ----------------------> direct_answer --> END
      |  route == "tools"
    agent <------------------+
      |  tool calls?         |
      +--> tools ------------+
      |  no tool calls
    reviewer --approved / retries used up--> END
      |  rejected
      +--> agent   (with the reviewer's feedback, at most MAX_REVIEW_RETRIES times)

Why a custom graph instead of a prebuilt ReAct agent:
- the router skips the tool loop (and its latency) for small talk,
- the tool loop has an explicit iteration cap,
- the reviewer checks the draft against the tool results before the user sees it.
"""

from __future__ import annotations

import logging
from typing import Literal, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from . import config, prompts

logger = logging.getLogger(__name__)

REVIEW_FEEDBACK_PREFIX = "[Reviewer feedback]"


class AgentState(MessagesState):
    """Conversation messages plus per-turn bookkeeping."""

    route: Literal["tools", "direct"]
    tool_rounds: int
    review_attempts: int
    review_done: bool     # True when the reviewer lets the answer through
    review_verdict: str   # "approved" | "rejected" | "skipped" - shown in the trace


class RouteDecision(BaseModel):
    """Router output."""

    route: Literal["tools", "direct"] = Field(description='"tools" or "direct"')


class Review(BaseModel):
    """Reviewer output."""

    approved: bool = Field(description="true if the draft answer is correct and grounded")
    feedback: str = Field(default="", description="what to fix when not approved")


def message_text(message: AnyMessage) -> str:
    """Message content as plain text.

    Content is either a string or a list of content blocks; MCP tool results
    arrive as blocks such as [{"type": "text", "text": "..."}].
    """
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else str(block.get("text", ""))
        for block in content
        if isinstance(block, str) or block.get("type") == "text"
    )


def _last_human_message(messages: Sequence[AnyMessage]) -> HumanMessage:
    """The user's latest question (reviewer feedback is also a HumanMessage, so skip it)."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and not message_text(message).startswith(REVIEW_FEEDBACK_PREFIX):
            return message
    raise ValueError("no user message in state")


def _current_turn(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Messages from the user's latest question onwards."""
    question = _last_human_message(messages)
    index = max(i for i, message in enumerate(messages) if message is question)
    return list(messages[index:])


def build_graph(
    llm: BaseChatModel,
    tools: Sequence[BaseTool],
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Compile the workflow for the given chat model and tools."""
    llm_with_tools = llm.bind_tools(tools)
    router_llm = llm.with_structured_output(RouteDecision)
    reviewer_llm = llm.with_structured_output(Review)

    async def router(state: AgentState) -> dict:
        question = _last_human_message(state["messages"])
        try:
            decision = await router_llm.ainvoke([SystemMessage(prompts.ROUTER_PROMPT), question])
            route = decision.route
        except ValueError:  # malformed JSON / schema mismatch; connection errors still propagate
            logger.warning("router returned invalid output, defaulting to 'tools'")
            route = "tools"
        # A new user turn starts here, so reset the per-turn counters.
        return {"route": route, "tool_rounds": 0, "review_attempts": 0, "review_done": False, "review_verdict": ""}

    async def direct_answer(state: AgentState) -> dict:
        reply = await llm.ainvoke([SystemMessage(prompts.DIRECT_PROMPT), *state["messages"]])
        return {"messages": [reply]}

    async def agent(state: AgentState) -> dict:
        history = [SystemMessage(prompts.AGENT_PROMPT), *state["messages"]]
        if state["tool_rounds"] >= config.MAX_TOOL_ROUNDS:
            # Limit reached: call the model WITHOUT tools so it has to produce an answer.
            reply = await llm.ainvoke([*history, HumanMessage(prompts.FINAL_ANSWER_NUDGE)])
            return {"messages": [reply]}
        reply = await llm_with_tools.ainvoke(history)
        if reply.tool_calls:
            return {"messages": [reply], "tool_rounds": state["tool_rounds"] + 1}
        return {"messages": [reply]}

    async def reviewer(state: AgentState) -> dict:
        turn = _current_turn(state["messages"])
        question, draft = turn[0], turn[-1]
        tool_results = "\n\n".join(
            f"{message.name}: {message_text(message)}" for message in turn if isinstance(message, ToolMessage)
        )
        review_input = (
            f"User question:\n{message_text(question)}\n\n"
            f"Tool results:\n{tool_results or '(no tools were called)'}\n\n"
            f"Draft answer:\n{message_text(draft)}"
        )
        try:
            review = await reviewer_llm.ainvoke([SystemMessage(prompts.REVIEWER_PROMPT), HumanMessage(review_input)])
        except ValueError:  # malformed JSON / schema mismatch: fail open rather than block the answer
            logger.warning("reviewer returned invalid output, accepting the draft")
            return {"review_done": True, "review_verdict": "skipped"}

        if review.approved:
            return {"review_done": True, "review_verdict": "approved"}
        if state["review_attempts"] >= config.MAX_REVIEW_RETRIES:
            # Retries used up: return the latest draft rather than loop forever.
            return {"review_done": True, "review_verdict": "rejected"}
        feedback = HumanMessage(
            f"{REVIEW_FEEDBACK_PREFIX} Your draft was rejected: {review.feedback or 'it is not grounded in the tool results.'} "
            "Fix it. Use the tools again if you need more data."
        )
        return {
            "messages": [feedback],
            "review_done": False,
            "review_verdict": "rejected",
            "review_attempts": state["review_attempts"] + 1,
        }

    def after_router(state: AgentState) -> Literal["agent", "direct_answer"]:
        return "agent" if state["route"] == "tools" else "direct_answer"

    def after_agent(state: AgentState) -> Literal["tools", "reviewer"]:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "reviewer"

    def after_reviewer(state: AgentState) -> Literal["agent", "__end__"]:
        return END if state["review_done"] else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("router", router)
    graph.add_node("direct_answer", direct_answer)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(list(tools)))
    graph.add_node("reviewer", reviewer)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", after_router)
    graph.add_edge("direct_answer", END)
    graph.add_conditional_edges("agent", after_agent)
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("reviewer", after_reviewer)

    return graph.compile(checkpointer=checkpointer)


def final_answer(messages: Sequence[AnyMessage]) -> str:
    """Text of the last assistant message."""
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return message_text(message)
    return ""
