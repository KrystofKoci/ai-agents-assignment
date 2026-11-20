"""Connect to the MCP server and expose its tools to LangGraph."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.client.stdio import get_default_environment

from . import config

SERVER_NAME = "lead-tools"


def server_connection() -> dict:
    """How to start the MCP server: as a child process speaking MCP over stdio."""
    return {
        "transport": "stdio",
        "command": sys.executable,  # the same interpreter (and virtualenv) as the agent
        "args": [str(config.MCP_SERVER_PATH)],
        # A stdio server only inherits a minimal environment, so pass its settings explicitly.
        "env": {
            **get_default_environment(),
            "LEADS_DB_PATH": str(config.LEADS_DB_PATH),
            "WORKSPACE_DIR": str(config.WORKSPACE_DIR),
        },
    }


@asynccontextmanager
async def mcp_tools() -> AsyncIterator[list[BaseTool]]:
    """Yield the MCP server's tools as LangChain tools.

    One server process and one MCP session stay open for the whole `async with`
    block, instead of starting a new process for every tool call.
    """
    client = MultiServerMCPClient({SERVER_NAME: server_connection()})
    async with client.session(SERVER_NAME) as session:
        yield await load_mcp_tools(session)
