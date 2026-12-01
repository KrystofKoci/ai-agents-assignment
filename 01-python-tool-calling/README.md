# Task 1: LLM API call with a tool

`tool_calling.py` sends a question to an LLM through the **OpenAI Python SDK** (chat completions API) together with the definition of one tool, `calculate`. When the model asks for the tool, the script runs it and **sends the result back to the model**, which then writes the final answer.

```
user question ──► LLM ──► tool call: calculate("(2480 * 0.15) + 12 ** 2")
                              │
                    script runs the tool ──► "516.0"
                              │
                  tool result ──► LLM ──► "15% of 2480 plus 12 squared is 516."
```

The project is managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml`, `uv.lock`, `.python-version`) and configured through a `.env` file (`python-dotenv`).

## Run

```powershell
# 1. Configuration
Copy-Item .env.example .env      # macOS/Linux: cp .env.example .env
notepad .env

# 2. Environment and dependencies (openai, python-dotenv)
uv sync

# 3. Run
uv run tool_calling.py "What is 15% of 2480, plus 12 squared?"
```

Expected output (the wording of the answer depends on the model):

```
Using model: gpt-4o
Question: What is 15% of 2480, plus 12 squared?
  [tool] calculate({'expression': '(2480 * 0.15) + 12 ** 2'}) -> 516.0
Answer: 15% of 2480 plus 12 squared is 516.
```

### Which model?

The code is the same for every provider; only `.env` changes:

| Provider | `.env` |
|----------|--------|
| **OpenAI** (as in the lesson) | `OPENAI_API_KEY=sk-...`, `OPENAI_MODEL=gpt-4o` |
| **Local Ollama** (free, no key) | `OPENAI_API_KEY=ollama`, `OPENAI_BASE_URL=http://localhost:11434/v1`, `OPENAI_MODEL=qwen2.5:7b` |

Ollama exposes an OpenAI-compatible API, so the OpenAI SDK talks to it unchanged. The model must support tool calling (`ollama pull qwen2.5:7b`, or start the stack in the [root README](../README.md)). The same works for LM Studio, OpenRouter and other OpenAI-compatible endpoints.

## How it works

1. `ask()` sends the system prompt, the question and the JSON Schema of the tool to `client.chat.completions.create(..., tools=tools, tool_choice="auto")`.
2. If `response.choices[0].message.tool_calls` is set, the assistant message (with its `tool_calls`) is added to the history and each call is dispatched: `json.loads(tool_call.function.arguments)` → `available_functions[name](**args)`.
3. The result is appended as a `{"role": "tool", "tool_call_id": ..., "content": ...}` message and the model is called again.
4. The loop ends when the model replies with text. It also ends after `MAX_ITERATIONS` (5) rounds, so a model that keeps calling tools cannot loop forever.

The calculator does not use `eval()`. The expression is parsed into an AST and only numbers, arithmetic operators and a short list of math functions are evaluated. Tool errors (division by zero, invalid syntax, unknown tool) are returned to the model as text, so it can correct itself.

## Tests

From the repository root: `python -m pytest tests/test_task1_tool_calling.py`. A small fake OpenAI server (`tests/fake_openai.py`) plays the model, so no API key or Ollama is needed.
