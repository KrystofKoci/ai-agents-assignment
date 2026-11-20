"""Task 1 - call an LLM API, let it use a tool, and return the tool result to the LLM.

The script talks to a local Ollama server and exposes one tool, `calculate`.
The flow is the classic tool-calling loop:

    1. Send the user's question plus the tool definition to the LLM.
    2. If the LLM answers with tool calls, run them locally.
    3. Append each result as a `tool` message and call the LLM again.
    4. Stop when the LLM answers in plain text.

Usage:
    python tool_calling.py "What is 15% of 2480, plus 12 squared?"
    python tool_calling.py            # runs the built-in example question

Configuration (environment variables):
    OLLAMA_HOST   Ollama base URL, default http://localhost:11434
    OLLAMA_MODEL  model with tool-calling support, default qwen2.5:7b
"""

from __future__ import annotations

import ast
import math
import operator
import os
import sys
from typing import Any, Callable

import ollama

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = (
    "You are a precise assistant. For any arithmetic, call the `calculate` tool "
    "instead of computing in your head, then answer using the tool result."
)

# --------------------------------------------------------------------------- #
# The tool: a calculator that evaluates arithmetic WITHOUT eval().
# The expression is parsed to an AST and only whitelisted nodes are evaluated,
# so input such as "__import__('os').system(...)" is rejected, not executed.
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
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_MAX_EXPONENT = 1000  # keeps e.g. 9**9**9 from freezing the process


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
    raise ValueError("unsupported expression: only numbers, + - * / // % **, parentheses, "
                     f"{', '.join(sorted(_FUNCTIONS))}, pi and e are allowed")


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression and return the result as text.

    Errors are returned as text too, so the LLM can read them and correct itself.
    """
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
        return str(_evaluate(tree))
    except ZeroDivisionError:
        return "Error: division by zero"
    except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
        return f"Error: {exc}"


# JSON Schema description of the tool - this is what the LLM actually sees.
CALCULATE_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "Evaluate an arithmetic expression and return the exact numeric result. "
            "Supports + - * / // % ** and parentheses, the functions sqrt, abs, round, "
            "min, max, log, log10, sin, cos, tan and the constants pi and e."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The expression to evaluate, e.g. '(2480 * 0.15) + 12 ** 2'",
                }
            },
            "required": ["expression"],
        },
    },
}

TOOLS: dict[str, Callable[..., str]] = {"calculate": calculate}


def run_tool(name: str, arguments: dict[str, Any]) -> str:
    """Dispatch one tool call requested by the LLM."""
    tool = TOOLS.get(name)
    if tool is None:
        return f"Error: unknown tool '{name}'. Available tools: {', '.join(TOOLS)}"
    try:
        return tool(**arguments)
    except TypeError as exc:  # the LLM sent wrong or missing arguments
        return f"Error: invalid arguments for '{name}': {exc}"


# --------------------------------------------------------------------------- #
# The tool-calling loop
# --------------------------------------------------------------------------- #

def ask(question: str, client: ollama.Client | None = None, verbose: bool = True) -> str:
    """Answer `question`, letting the LLM call tools as often as it needs."""
    client = client or ollama.Client(host=OLLAMA_HOST)
    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            tools=[CALCULATE_TOOL],
            options={"temperature": 0},
        )
        message = response.message
        messages.append(message)  # keep the assistant turn (incl. tool calls) in the history

        if not message.tool_calls:
            return message.content or ""

        for call in message.tool_calls:
            name, arguments = call.function.name, dict(call.function.arguments)
            result = run_tool(name, arguments)
            if verbose:
                print(f"  [tool] {name}({arguments}) -> {result}")
            # Return the tool result to the LLM.
            messages.append({"role": "tool", "tool_name": name, "content": result})

    return f"Stopped: the model was still calling tools after {MAX_TOOL_ROUNDS} rounds."


def main() -> int:
    question = " ".join(sys.argv[1:]) or "What is 15% of 2480, plus 12 squared?"
    print(f"Question: {question}")
    try:
        answer = ask(question)
    except ollama.ResponseError as exc:
        print(f"Ollama returned an error: {exc.error}", file=sys.stderr)
        print(f"Is the model pulled?  ollama pull {OLLAMA_MODEL}", file=sys.stderr)
        return 1
    except ConnectionError:
        print(f"Cannot reach Ollama at {OLLAMA_HOST}. Is it running?", file=sys.stderr)
        return 1
    print(f"Answer: {answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
