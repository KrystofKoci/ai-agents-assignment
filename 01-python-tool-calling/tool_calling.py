"""Task 1 - call an LLM API, let it use a tool, and return the tool result to the LLM.

The script uses the OpenAI Python SDK (chat completions + tools) and exposes one
tool, `calculate`. The flow is the classic tool-calling loop:

    1. Send the user's question plus the tool definition to the LLM.
    2. If the LLM answers with `tool_calls`, run them locally.
    3. Append each result as a `tool` message and call the LLM again.
    4. Stop when the LLM answers in plain text.

Usage:
    uv run tool_calling.py "What is 15% of 2480, plus 12 squared?"
    uv run tool_calling.py            # runs the built-in example question

Configuration (.env, see .env.example):
    OPENAI_API_KEY   API key (for Ollama any non-empty value, e.g. "ollama")
    OPENAI_BASE_URL  optional; e.g. http://localhost:11434/v1 for a local Ollama
    OPENAI_MODEL     model with tool-calling support, default gpt-4o
"""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import sys
from typing import Any, Callable

import openai
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")
MAX_ITERATIONS = 5

SYSTEM_PROMPT = (
    "You are a precise assistant. For any arithmetic, call the `calculate` tool "
    "instead of computing in your head, then answer using the tool result."
)

# --------------------------------------------------------------------------- #
# Function implementation: a calculator that evaluates arithmetic WITHOUT eval().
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


# --------------------------------------------------------------------------- #
# Define custom tools (standard OpenAI tool schema) - this is what the LLM sees.
# --------------------------------------------------------------------------- #

tools = [
    {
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
]

available_functions: dict[str, Callable[..., str]] = {"calculate": calculate}


def run_tool(name: str, arguments: dict[str, Any]) -> str:
    """Dispatch one tool call requested by the LLM."""
    function_to_call = available_functions.get(name)
    if function_to_call is None:
        return f"Error: unknown tool '{name}'. Available tools: {', '.join(available_functions)}"
    try:
        return function_to_call(**arguments)
    except TypeError as exc:  # the LLM sent wrong or missing arguments
        return f"Error: invalid arguments for '{name}': {exc}"


# --------------------------------------------------------------------------- #
# The tool-calling loop
# --------------------------------------------------------------------------- #

def make_client() -> OpenAI:
    """OpenAI client from .env. With OPENAI_BASE_URL it talks to any compatible API (Ollama, LM Studio...)."""
    return OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )


def ask(question: str, client: OpenAI | None = None, verbose: bool = True) -> str:
    """Answer `question`, letting the LLM call tools as often as it needs."""
    client = client or make_client()
    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for _ in range(MAX_ITERATIONS):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,  # custom tools
            tool_choice="auto",  # allow the AI to decide if a tool should be called
            temperature=0,
        )
        response_message = response.choices[0].message

        # No tool calls - we have our final answer.
        if not response_message.tool_calls:
            return response_message.content or ""

        # Add the assistant's message with tool calls to history.
        messages.append(
            {
                "role": "assistant",
                "content": response_message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in response_message.tool_calls
                ],
            }
        )

        # Process ALL tool calls.
        for tool_call in response_message.tool_calls:
            function_name = tool_call.function.name
            try:
                function_args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                function_args, function_response = {}, f"Error: invalid JSON arguments: {exc}"
            else:
                function_response = run_tool(function_name, function_args)
            if verbose:
                print(f"  [tool] {function_name}({function_args}) -> {function_response}")

            # Add tool response to messages, so the LLM gets the result back.
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": function_name,
                    "content": function_response,
                }
            )
        # Continue the loop to get the next response.

    return f"Stopped: the model was still calling tools after {MAX_ITERATIONS} iterations."


def main() -> int:
    question = " ".join(sys.argv[1:]) or "What is 15% of 2480, plus 12 squared?"
    print(f"Using model: {MODEL}" + (f" (base_url={os.environ.get('OPENAI_BASE_URL')})" if os.environ.get("OPENAI_BASE_URL") else ""))
    print(f"Question: {question}")
    try:
        answer = ask(question)
    except openai.AuthenticationError:
        print("Authentication failed. Is OPENAI_API_KEY set in .env?", file=sys.stderr)
        return 1
    except openai.NotFoundError as exc:
        print(f"Model not found: {exc}", file=sys.stderr)
        print(f"For Ollama run:  ollama pull {MODEL}", file=sys.stderr)
        return 1
    except openai.APIConnectionError:
        print(f"Cannot reach the API at {os.environ.get('OPENAI_BASE_URL') or 'api.openai.com'}. Is it running?", file=sys.stderr)
        return 1
    except openai.OpenAIError as exc:  # e.g. no OPENAI_API_KEY at all
        print(f"OpenAI client error: {exc}", file=sys.stderr)
        print("Copy .env.example to .env and fill it in.", file=sys.stderr)
        return 1
    print(f"Answer: {answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
