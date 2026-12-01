"""Connect to the MCP server and expose its tools to LangGraph.

The agent has no tools of its own. It starts `mcp_server/server.py` as a child
process, asks it over MCP which tools it offers (`tools/list`) and wraps each one
as a LangChain tool that forwards the call (`tools/call`). The MCP client is
FastMCP's `Client`, so client and server speak the same protocol version.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from langchain_core.tools import BaseTool, StructuredTool

from . import config


def server_transport() -> StdioTransport:
    """How to start the MCP server: as a child process speaking MCP over stdio."""
    return StdioTransport(
        command=sys.executable,  # the same interpreter (and virtualenv) as the agent
        args=[str(config.MCP_SERVER_PATH)],
        # Pass the server its settings explicitly.
        env={
            **os.environ,
            "FASTMCP_LOG_LEVEL": "WARNING",  # keep the server quiet on stderr
            "LEADS_DB_PATH": str(config.LEADS_DB_PATH),
            "WORKSPACE_DIR": str(config.WORKSPACE_DIR),
        },
    )


def _as_langchain_tool(client: Client, tool: Any) -> BaseTool:
    """Wrap one MCP tool definition as a LangChain tool that calls it through `client`."""

    async def call(**arguments: Any) -> str:
        result = await client.call_tool(tool.name, arguments, raise_on_error=False)
        text = "\n".join(block.text for block in result.content if getattr(block, "type", "") == "text")
        # A failed tool is a result, not a crash: the model reads the error and can try again.
        return f"Error: {text}" if result.is_error and not text.startswith("Error") else text

    return StructuredTool.from_function(
        coroutine=call,
        name=tool.name,
        description=tool.description or tool.name,
        args_schema=tool.input_schema,  # the JSON Schema published by the server
    )


@asynccontextmanager
async def mcp_tools() -> AsyncIterator[list[BaseTool]]:
    """Yield the MCP server's tools as LangChain tools.

    One server process and one MCP client stay open for the whole `async with`
    block, instead of starting a new process for every tool call.
    """
    async with Client(server_transport()) as client:
        yield [_as_langchain_tool(client, tool) for tool in await client.list_tools()]
