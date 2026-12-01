"""Tests for the task 2 MCP server, run through a real in-memory MCP session.

    uv run pytest
"""

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

import server


async def test_lists_both_tools():
    async with Client(server.mcp) as client:
        assert sorted(tool.name for tool in await client.list_tools()) == ["calculate", "wikipedia_summary"]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("2 + 3 * 4", 14), ("round(5 / 14 * 100, 1)", 35.7), ("2 ^ 10", 1024), ("sqrt(144) + abs(-3)", 15)],
)
async def test_calculate(expression, expected):
    async with Client(server.mcp) as client:
        result = await client.call_tool("calculate", {"expression": expression})
    assert result.structured_content == {"expression": expression, "result": expected}


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').system('echo hacked')", "open('/etc/passwd').read()", "(1).__class__", "9 ** 9 ** 9", "1 / 0", "2 +"],
)
async def test_calculate_rejects_unsafe_or_invalid_input(expression):
    async with Client(server.mcp) as client:
        with pytest.raises(ToolError):
            await client.call_tool("calculate", {"expression": expression})


async def test_tool_error_is_a_result_not_a_crash():
    async with Client(server.mcp) as client:
        result = await client.call_tool("calculate", {"expression": "1 / 0"}, raise_on_error=False)
    assert result.is_error
    assert "division by zero" in result.content[0].text


def _fake_wikipedia(monkeypatch, handler):
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        server.httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs)
    )


async def test_wikipedia_summary(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "en.wikipedia.org"
        assert request.url.params["gsrsearch"] == "Galway"
        page = {"title": "Galway", "extract": "Galway is a city\nin Ireland.", "fullurl": "https://en.wikipedia.org/wiki/Galway"}
        return httpx.Response(200, json={"query": {"pages": {"1": page}}})

    _fake_wikipedia(monkeypatch, handler)
    async with Client(server.mcp) as client:
        result = await client.call_tool("wikipedia_summary", {"topic": "Galway"})
    assert result.structured_content == {
        "title": "Galway",
        "summary": "Galway is a city in Ireland.",
        "url": "https://en.wikipedia.org/wiki/Galway",
    }


async def test_wikipedia_summary_not_found_and_bad_language(monkeypatch):
    _fake_wikipedia(monkeypatch, lambda request: httpx.Response(200, json={"batchcomplete": ""}))
    async with Client(server.mcp) as client:
        with pytest.raises(ToolError, match="no Wikipedia article"):
            await client.call_tool("wikipedia_summary", {"topic": "qwertyuiop"})
        with pytest.raises(ToolError, match="language"):
            await client.call_tool("wikipedia_summary", {"topic": "Galway", "language": "evil.example.com/"})
