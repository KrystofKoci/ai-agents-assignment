"""Task 3: the Wikipedia tool, with the HTTP layer mocked (no network needed)."""

import asyncio
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

SERVER = Path(__file__).resolve().parent.parent / "03-langgraph-mcp-agent" / "mcp_server" / "server.py"


@pytest.fixture()
def server(monkeypatch):
    spec = importlib.util.spec_from_file_location("lead_tools_server", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def use_fake_wikipedia(server, monkeypatch, handler):
    real_client = httpx.AsyncClient

    def client_factory(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(server.httpx, "AsyncClient", client_factory)


def test_summary_is_built_from_search_and_extract(server, monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.params.get("list") == "search":
            return httpx.Response(200, json={"query": {"search": [{"title": "Bristol"}]}})
        return httpx.Response(200, json={"query": {"pages": {"36741": {
            "title": "Bristol",
            "extract": "Bristol is a city in South West England.",
            "fullurl": "https://en.wikipedia.org/wiki/Bristol",
        }}}})

    use_fake_wikipedia(server, monkeypatch, handler)
    result = json.loads(asyncio.run(server.wikipedia_summary("bristol city")))

    assert result == {
        "title": "Bristol",
        "summary": "Bristol is a city in South West England.",
        "url": "https://en.wikipedia.org/wiki/Bristol",
    }
    assert seen[0].url.host == "en.wikipedia.org" and seen[0].url.params["srsearch"] == "bristol city"
    assert seen[1].url.params["titles"] == "Bristol"
    assert "ai-agents-assignment" in seen[0].headers["user-agent"]  # Wikipedia requires a descriptive UA


def test_language_selects_the_wikipedia_edition(server, monkeypatch):
    hosts = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return httpx.Response(200, json={"query": {"search": []}})

    use_fake_wikipedia(server, monkeypatch, handler)
    assert asyncio.run(server.wikipedia_summary("Brno", language="cs")) == "No Wikipedia article found for 'Brno'."
    assert hosts == ["cs.wikipedia.org"]


def test_invalid_language_is_rejected_before_any_request(server, monkeypatch):
    use_fake_wikipedia(server, monkeypatch, lambda request: pytest.fail("no request expected"))
    assert asyncio.run(server.wikipedia_summary("x", language="en.evil.example/")).startswith("Error:")


def test_http_errors_are_returned_as_text(server, monkeypatch):
    use_fake_wikipedia(server, monkeypatch, lambda request: httpx.Response(503))
    assert asyncio.run(server.wikipedia_summary("Bristol")).startswith("Error: Wikipedia request failed")
