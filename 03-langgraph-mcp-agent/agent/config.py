"""Runtime configuration, read from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
# Ollama's default context window is small; tool schemas plus tool results need more room.
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))

MCP_SERVER_PATH = PROJECT_DIR / "mcp_server" / "server.py"
LEADS_DB_PATH = Path(os.environ.get("LEADS_DB_PATH", PROJECT_DIR / "data" / "leads.db"))
WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", PROJECT_DIR / "workspace"))

# Safety limits for the graph.
MAX_TOOL_ROUNDS = 6      # agent <-> tools iterations per user turn
MAX_REVIEW_RETRIES = 1   # how many times the reviewer may send the answer back
