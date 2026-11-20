"""Make the task folders importable from the tests."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in ("01-python-tool-calling", "03-langgraph-mcp-agent", "tests"):
    sys.path.insert(0, str(ROOT / folder))
