"""Runtime configuration, read from .env / environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env (see .env.example).
load_dotenv(PROJECT_DIR / ".env")

# The LLM is reached through the OpenAI API shape. With OPENAI_BASE_URL it is any
# compatible server (Ollama, LM Studio, OpenRouter...); without it, OpenAI itself.
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL") or None
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")

MCP_SERVER_PATH = PROJECT_DIR / "mcp_server" / "server.py"
LEADS_DB_PATH = Path(os.environ.get("LEADS_DB_PATH", PROJECT_DIR / "data" / "leads.db"))
WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", PROJECT_DIR / "workspace"))

# Safety limits for the graph.
MAX_TOOL_ROUNDS = 6      # agent <-> tools iterations per user turn
MAX_REVIEW_RETRIES = 1   # how many times the reviewer may send the answer back
