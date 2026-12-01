"""A tiny stand-in for the OpenAI chat completions API, used by the task 1 tests.

It implements just enough of POST /v1/chat/completions for the `openai` client.
The "model" is a Python function supplied by each test, so tests are fast,
deterministic and need no API key. The same endpoint shape is served by Ollama,
LM Studio and others, so this checks the plumbing of the tool-calling loop:
tool schemas sent, `tool_calls` parsed, tool results returned with `tool_call_id`.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from openai import OpenAI

Responder = Callable[[dict[str, Any]], dict[str, Any]]


def tool_call(name: str, /, **arguments: Any) -> dict[str, Any]:
    """Assistant message that asks for one tool call."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def text(content: str) -> dict[str, Any]:
    """Assistant message with plain text."""
    return {"role": "assistant", "content": content}


class FakeOpenAI:
    """Context manager that serves a fake OpenAI API on a free localhost port."""

    def __init__(self, responder: Responder) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # keep test output clean
                pass

            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                fake.requests.append(body)
                message = fake.responder(body)
                payload = {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model", "fake"),
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def client(self) -> OpenAI:
        return OpenAI(api_key="fake", base_url=self.url, max_retries=0)

    def __enter__(self) -> "FakeOpenAI":
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
