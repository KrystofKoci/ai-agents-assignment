"""Task 3 - command-line chat with the LangGraph + MCP lead assistant.

Usage:
    python main.py                               # interactive chat
    python main.py "How many leads are won?"     # one question, then exit
    python main.py --quiet "..."                 # hide the step-by-step trace

Requires a running Ollama server with the configured model (see README.md).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

from agent import config
from agent.graph import build_graph, final_answer, message_text
from agent.mcp_tools import mcp_tools
from data.init_db import init_db


def _shorten(text: str, limit: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def print_step(node: str, update: dict) -> None:
    """Print what one graph node just did."""
    if node == "router":
        print(f"  [router]   route = {update['route']}")
    elif node == "reviewer":
        print(f"  [reviewer] {update.get('review_verdict')}")
        for message in update.get("messages", []):
            print(f"             {_shorten(message_text(message))}")
    else:
        for message in update.get("messages", []):
            if isinstance(message, AIMessage) and message.tool_calls:
                for call in message.tool_calls:
                    print(f"  [agent]    calls {call['name']}({_shorten(call['args'], 150)})")
            elif isinstance(message, ToolMessage):
                print(f"  [tool]     {message.name} -> {_shorten(message_text(message))}")
            elif isinstance(message, AIMessage):
                print(f"  [{node}]    draft answer ready")


async def answer(graph, question: str, thread_id: str, trace: bool) -> str:
    """Run one user turn through the graph and return the final answer."""
    run_config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
    async for chunk in graph.astream(
        {"messages": [HumanMessage(question)]}, run_config, stream_mode="updates"
    ):
        if trace:
            for node, update in chunk.items():
                if update:
                    print_step(node, update)
    state = await graph.aget_state(run_config)
    return final_answer(state.values["messages"])


async def run(question: str | None, trace: bool) -> int:
    if init_db(config.LEADS_DB_PATH):
        print(f"Created demo database at {config.LEADS_DB_PATH}")

    llm = ChatOllama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_HOST,
        temperature=0,
        num_ctx=config.OLLAMA_NUM_CTX,
    )

    async with mcp_tools() as tools:
        # InMemorySaver keeps the conversation for this process, so follow-up questions work.
        graph = build_graph(llm, tools, checkpointer=InMemorySaver())
        thread_id = str(uuid.uuid4())

        if question:
            print(await answer(graph, question, thread_id, trace))
            return 0

        print(f"Lead assistant ({config.OLLAMA_MODEL}, {len(tools)} MCP tools). Empty line or 'exit' to quit.")
        while True:
            try:
                user_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if user_input.lower() in {"", "exit", "quit"}:
                break
            print(f"\nAssistant: {await answer(graph, user_input, thread_id, trace)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LangGraph + MCP lead assistant")
    parser.add_argument("question", nargs="*", help="ask one question and exit (omit for interactive chat)")
    parser.add_argument("--quiet", action="store_true", help="do not print the router/tool/reviewer trace")
    args = parser.parse_args()

    # Windows consoles often default to a legacy code page; avoid crashes on non-ASCII output.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    try:
        return asyncio.run(run(" ".join(args.question) or None, trace=not args.quiet))
    except Exception as exc:  # noqa: BLE001 - top-level CLI error message
        root = exc
        while isinstance(root, BaseExceptionGroup) and root.exceptions:
            root = root.exceptions[0]
        print(f"Error: {root}", file=sys.stderr)
        if "connect" in str(root).lower():
            print(f"Is Ollama running at {config.OLLAMA_HOST}?", file=sys.stderr)
        elif "not found" in str(root).lower():
            print(f"Is the model pulled?  ollama pull {config.OLLAMA_MODEL}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
