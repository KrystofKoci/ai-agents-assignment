# Task 1: LLM API call with a tool

`tool_calling.py` sends a question to a local Ollama model together with the definition of one tool, `calculate`. When the model asks for the tool, the script runs it and **sends the result back to the model**, which then writes the final answer.

```
user question ──► LLM ──► tool call: calculate("(2480 * 0.15) + 12 ** 2")
                              │
                    script runs the tool ──► "516.0"
                              │
                  tool result ──► LLM ──► "15% of 2480 plus 12 squared is 516."
```

## Run

Ollama must be running with the model pulled (see the [root README](../README.md)).

```powershell
pip install -r requirements.txt
python tool_calling.py "What is 15% of 2480, plus 12 squared?"
```

Expected output (the wording of the answer depends on the model):

```
Question: What is 15% of 2480, plus 12 squared?
  [tool] calculate({'expression': '(2480 * 0.15) + 12 ** 2'}) -> 516.0
Answer: 15% of 2480 plus 12 squared is 516.
```

Configuration: `OLLAMA_HOST` (default `http://localhost:11434`) and `OLLAMA_MODEL` (default `qwen2.5:7b`).

## How it works

1. `ask()` sends the system prompt, the question and the JSON Schema of the tool to `/api/chat`.
2. If the reply contains `tool_calls`, each call is dispatched by `run_tool()`.
3. The result is appended to the conversation as a `tool` message and the model is called again.
4. The loop ends when the model replies with text. It also ends after 5 rounds, so a model that keeps calling tools cannot loop forever.

The calculator does not use `eval()`. The expression is parsed into an AST and only numbers, arithmetic operators and a short list of math functions are evaluated. Tool errors (division by zero, invalid syntax, unknown tool) are returned to the model as text, so it can correct itself.
