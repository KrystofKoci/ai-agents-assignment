"""A tiny stand-in for the Ollama HTTP API, used by the tests.

It implements just enough of POST /api/chat (streaming and non-streaming) for the
`ollama` client and `langchain-ollama`. The "model" is a Python function supplied
by each test, so tests are fast, deterministic and need no GPU or model download.

This checks the plumbing (tool schemas sent, tool results returned, graph routing).
It says nothing about how well a real model chooses tools - try that with Ollama.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

Responder = Callable[[dict[str, Any]], dict[str, Any]]


def tool_call(name: str, /, **arguments: Any) -> dict[str, Any]:
    """Assistant message that asks for one tool call."""
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def text(content: str) -> dict[str, Any]:
    """Assistant message with plain text (or a JSON string for structured output)."""
    return {"role": "assistant", "content": content}


class FakeOllama:
    """Context manager that serves a fake Ollama on a free localhost port."""

    def __init__(self, responder: Responder) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # keep test output clean
                pass

            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/api/chat":
                    self.send_error(404)
                    return
                fake.requests.append(body)
                payload = {
                    "model": body.get("model", "fake"),
                    "created_at": "2026-01-01T00:00:00Z",
                    "message": fake.responder(body),
                    "done": True,
                    "done_reason": "stop",
                }
                data = (json.dumps(payload) + "\n").encode()
                self.send_response(200)
                self.send_header(
                    "Content-Type", "application/x-ndjson" if body.get("stream") else "application/json"
                )
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> "FakeOllama":
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
