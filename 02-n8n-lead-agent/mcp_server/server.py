"""MCP server for task 2: helper tools the n8n Lead Agent reaches over the Model Context Protocol.

The database tools of the agent are native n8n PostgreSQL nodes. Everything that is
not SQL lives here, behind one protocol, so any MCP client (n8n's "MCP Client Tool"
node, Claude Desktop, the MCP Inspector, a LangGraph agent...) can use the same tools.

Tools:
    calculate           exact arithmetic (no eval)
    wikipedia_summary   short summary of a Wikipedia article

Run:
    python server.py            # stdio transport (local clients, MCP Inspector)
    python server.py --http     # Streamable HTTP on 0.0.0.0:8000, endpoint /mcp (used by n8n)

Built with FastMCP 4 (pip install fastmcp).
"""

from __future__ import annotations

import argparse
import ast
import math
import operator
from typing import Any, Callable

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel

mcp = FastMCP(
    "lead-helper-tools",
    instructions=(
        "Helper tools for a sales-lead assistant: exact arithmetic for numbers taken from the "
        "lead database, and Wikipedia summaries for background on a city, industry or term."
    ),
)

# --------------------------------------------------------------------------- #
# calculate: arithmetic WITHOUT eval(). The expression is parsed to an AST and
# only whitelisted nodes are evaluated.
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
}
_MAX_EXPONENT = 1000  # keeps e.g. 9**9**9 from freezing the server


def _evaluate(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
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
    raise ValueError(
        "unsupported expression: only numbers, + - * / // % **, parentheses and "
        f"{', '.join(sorted(_FUNCTIONS))} are allowed"
    )


class Calculation(BaseModel):
    expression: str
    result: float


@mcp.tool(annotations={"readOnlyHint": True})
def calculate(expression: str) -> Calculation:
    """Evaluate an arithmetic expression exactly, e.g. '3 / 14 * 100' or 'round(5 / 14 * 100, 1)'.

    Supports + - * / // % ** and parentheses, and the functions sqrt, abs, round, min, max.
    Use it for every percentage, average, sum or difference instead of computing in your head.
    """
    try:
        value = _evaluate(ast.parse(expression.replace("^", "**"), mode="eval"))
    except ZeroDivisionError:
        raise ToolError("division by zero") from None
    except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
        raise ToolError(f"cannot evaluate '{expression}': {exc}") from None
    return Calculation(expression=expression, result=float(value))


# --------------------------------------------------------------------------- #
# wikipedia_summary
# --------------------------------------------------------------------------- #

class WikipediaSummary(BaseModel):
    title: str
    summary: str
    url: str


@mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": True})
async def wikipedia_summary(topic: str, language: str = "en") -> WikipediaSummary:
    """Return a short summary of the Wikipedia article about `topic`.

    Use it for background knowledge that is not in the lead database, e.g. about a city,
    an industry or a term. `language` is a Wikipedia language code such as 'en' or 'cs'.
    """
    if not language.isalpha() or len(language) > 3:
        raise ToolError("language must be a Wikipedia language code such as 'en' or 'cs'")
    url = f"https://{language.lower()}.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": topic,
        "gsrlimit": 1,
        "prop": "extracts|info",
        "exintro": 1,
        "explaintext": 1,
        "inprop": "url",
        "redirects": 1,
    }
    headers = {"User-Agent": "ai-agents-assignment/1.0 (course homework; MCP server)"}
    try:
        async with httpx.AsyncClient(timeout=15, headers=headers) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            pages = response.json().get("query", {}).get("pages", {})
    except (httpx.HTTPError, ValueError) as exc:
        raise ToolError(f"Wikipedia request failed: {exc}") from None
    if not pages:
        raise ToolError(f"no Wikipedia article found for '{topic}'")
    page = next(iter(pages.values()))
    summary = " ".join((page.get("extract") or "").split())
    if len(summary) > 1200:
        summary = summary[:1200].rsplit(" ", 1)[0] + "..."
    return WikipediaSummary(title=page.get("title", topic), summary=summary, url=page.get("fullurl", ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP helper tools for the n8n Lead Agent")
    parser.add_argument("--http", action="store_true", help="serve Streamable HTTP instead of stdio")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.http:
        mcp.run(transport="http", host=args.host, port=args.port)  # endpoint: /mcp
    else:
        mcp.run()  # stdio


if __name__ == "__main__":
    main()
