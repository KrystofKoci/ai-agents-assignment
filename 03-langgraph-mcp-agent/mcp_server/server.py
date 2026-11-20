"""MCP server exposing the agent's tools over stdio.

The tools are plain MCP tools, not LangChain tools, so any MCP client can use
them: the LangGraph agent in this folder, Claude Desktop, an IDE, n8n's MCP
client node, and so on.

Tools:
    describe_database   schema of the leads database
    query_database      read-only SQL (SELECT) against SQLite
    calculate           safe arithmetic
    wikipedia_summary   short summary of a Wikipedia article
    list_files / read_file / write_file   file access limited to one workspace folder

Run standalone (for MCP Inspector or another client):
    python mcp_server/server.py

Configuration (environment variables):
    LEADS_DB_PATH    SQLite file, default ../data/leads.db
    WORKSPACE_DIR    folder the file tools may touch, default ../workspace
"""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable

import httpx
from mcp.server.fastmcp import FastMCP

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("LEADS_DB_PATH", BASE_DIR / "data" / "leads.db")).resolve()
WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", BASE_DIR / "workspace")).resolve()

MAX_ROWS = 50
MAX_FILE_BYTES = 100_000
WIKIPEDIA_USER_AGENT = "ai-agents-assignment/1.0 (course project; MCP demo server)"

mcp = FastMCP(
    "lead-tools",
    log_level="WARNING",  # stderr stays quiet unless something goes wrong
    instructions=(
        "Tools for a sales-lead assistant: a read-only SQL database of companies, leads "
        "and activities, a calculator, Wikipedia summaries and a sandboxed file workspace."
    ),
)


# --------------------------------------------------------------------------- #
# Database (SQLite, read-only)
# --------------------------------------------------------------------------- #

def _connect() -> sqlite3.Connection:
    """Open the database read-only. `mode=ro` makes SQLite itself reject writes."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"database not found at {DB_PATH} - run `python data/init_db.py` first")
    connection = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


@mcp.tool()
def describe_database() -> str:
    """Return the tables and columns of the leads database (the CREATE TABLE statements).

    Call this before writing a query if you are not sure about table or column names.
    """
    try:
        with _connect() as connection:
            rows = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
    except (sqlite3.Error, FileNotFoundError) as exc:
        return f"Error: {exc}"
    return "\n\n".join(row["sql"] for row in rows)


@mcp.tool()
def query_database(sql: str) -> str:
    """Run ONE read-only SQL SELECT statement (SQLite dialect) and return the rows as JSON.

    Tables: companies, leads, activities. leads.company_id references companies.id and
    activities.lead_id references leads.id. Lead status is one of: new, contacted,
    replied, meeting, won, lost. At most 50 rows are returned.
    """
    statement = sql.strip().rstrip(";").strip()
    if not statement.lower().startswith(("select", "with")):
        return "Error: only SELECT statements are allowed."
    if ";" in statement:
        return "Error: send exactly one statement."
    try:
        with _connect() as connection:
            cursor = connection.execute(statement)
            rows = cursor.fetchmany(MAX_ROWS + 1)
    except (sqlite3.Error, FileNotFoundError) as exc:
        return f"Error: {exc}"
    truncated = len(rows) > MAX_ROWS
    payload: dict[str, Any] = {
        "row_count": min(len(rows), MAX_ROWS),
        "rows": [dict(row) for row in rows[:MAX_ROWS]],
    }
    if truncated:
        payload["note"] = f"Result truncated to the first {MAX_ROWS} rows; narrow the query."
    return json.dumps(payload, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# Calculator (AST-based, no eval)
# --------------------------------------------------------------------------- #

_BINARY_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "log": math.log,
    "log10": math.log10,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_MAX_EXPONENT = 1000


def _evaluate(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"exponent too large (limit {_MAX_EXPONENT})")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        return _FUNCTIONS[node.func.id](*(_evaluate(arg) for arg in node.args))
    raise ValueError("unsupported expression")


@mcp.tool()
def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression exactly, e.g. '(14 - 2) / 14 * 100'.

    Supports + - * / // % ** and parentheses, sqrt, abs, round, min, max, log, log10, pi, e.
    Use this for every calculation instead of computing mentally.
    """
    try:
        return str(_evaluate(ast.parse(expression.replace("^", "**"), mode="eval")))
    except ZeroDivisionError:
        return "Error: division by zero"
    except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
        return f"Error: {exc}"


# --------------------------------------------------------------------------- #
# Wikipedia
# --------------------------------------------------------------------------- #

@mcp.tool()
async def wikipedia_summary(topic: str, language: str = "en") -> str:
    """Look up a topic on Wikipedia and return the title, a short summary and the URL.

    Use for general background knowledge (a city, an industry, a concept).
    `language` is a Wikipedia language code such as 'en' or 'cs'.
    """
    if not language.isalpha() or len(language) > 10:
        return "Error: invalid language code."
    api = f"https://{language}.wikipedia.org/w/api.php"
    headers = {"User-Agent": WIKIPEDIA_USER_AGENT}
    try:
        async with httpx.AsyncClient(timeout=15, headers=headers, follow_redirects=True) as client:
            search = await client.get(
                api,
                params={"action": "query", "list": "search", "srsearch": topic, "srlimit": 1, "format": "json"},
            )
            search.raise_for_status()
            hits = search.json().get("query", {}).get("search", [])
            if not hits:
                return f"No Wikipedia article found for '{topic}'."
            title = hits[0]["title"]
            extract = await client.get(
                api,
                params={
                    "action": "query",
                    "prop": "extracts|info",
                    "exintro": 1,
                    "explaintext": 1,
                    "inprop": "url",
                    "redirects": 1,
                    "titles": title,
                    "format": "json",
                },
            )
            extract.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Error: Wikipedia request failed: {exc}"
    pages = extract.json().get("query", {}).get("pages", {})
    page = next(iter(pages.values()), {})
    summary = (page.get("extract") or "").strip()
    if not summary:
        return f"The article '{title}' has no summary."
    return json.dumps(
        {"title": page.get("title", title), "summary": summary[:1500], "url": page.get("fullurl", "")},
        ensure_ascii=False,
    )


# --------------------------------------------------------------------------- #
# Files (sandboxed to WORKSPACE_DIR)
# --------------------------------------------------------------------------- #

def _resolve_in_workspace(filename: str) -> Path:
    """Map a relative filename to a path inside the workspace; refuse anything outside it."""
    if not filename or filename.strip() != filename:
        raise ValueError("invalid file name")
    candidate = (WORKSPACE_DIR / filename).resolve()
    if candidate != WORKSPACE_DIR and WORKSPACE_DIR not in candidate.parents:
        raise ValueError("path is outside the workspace")
    return candidate


@mcp.tool()
def list_files() -> str:
    """List the files in the workspace folder (names relative to the workspace)."""
    if not WORKSPACE_DIR.is_dir():
        return "The workspace is empty."
    names = sorted(
        str(path.relative_to(WORKSPACE_DIR).as_posix())
        for path in WORKSPACE_DIR.rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    )
    return "\n".join(names) if names else "The workspace is empty."


@mcp.tool()
def read_file(filename: str) -> str:
    """Read a UTF-8 text file from the workspace folder. `filename` is relative to the workspace."""
    try:
        path = _resolve_in_workspace(filename)
        if not path.is_file():
            return f"Error: file '{filename}' does not exist. Use list_files to see what is available."
        if path.stat().st_size > MAX_FILE_BYTES:
            return f"Error: file is larger than {MAX_FILE_BYTES} bytes."
        return path.read_text(encoding="utf-8")
    except (ValueError, OSError, UnicodeDecodeError) as exc:
        return f"Error: {exc}"


@mcp.tool()
def write_file(filename: str, content: str) -> str:
    """Create or overwrite a UTF-8 text file in the workspace folder (e.g. a report or an e-mail draft).

    `filename` is relative to the workspace, e.g. 'report.md'.
    """
    try:
        path = _resolve_in_workspace(filename)
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            return f"Error: content is larger than {MAX_FILE_BYTES} bytes."
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except (ValueError, OSError) as exc:
        return f"Error: {exc}"
    return f"Saved {len(content)} characters to {path.relative_to(WORKSPACE_DIR).as_posix()}"


if __name__ == "__main__":
    mcp.run()  # stdio transport
