"""Task 3: the MCP server, exercised through a real MCP stdio session."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client

from data.init_db import init_db

SERVER = Path(__file__).resolve().parent.parent / "03-langgraph-mcp-agent" / "mcp_server" / "server.py"


@pytest.fixture()
def call(tmp_path):
    """Return call(tool, **arguments) -> text, backed by a fresh database and workspace."""
    database, workspace = tmp_path / "leads.db", tmp_path / "workspace"
    init_db(database)
    (tmp_path / "secret.txt").write_text("outside the workspace")
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env={**get_default_environment(), "LEADS_DB_PATH": str(database), "WORKSPACE_DIR": str(workspace)},
    )

    def run(tool=None, **arguments):
        async def session_call():
            async with stdio_client(parameters) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                if tool is None:
                    return sorted(t.name for t in (await session.list_tools()).tools)
                result = await session.call_tool(tool, arguments)
                return result.content[0].text

        return asyncio.run(session_call())

    return run


def test_server_lists_all_tools(call):
    assert call() == [
        "calculate",
        "describe_database",
        "list_files",
        "query_database",
        "read_file",
        "wikipedia_summary",
        "write_file",
    ]


def test_describe_database(call):
    schema = call("describe_database")
    for table in ("companies", "leads", "activities"):
        assert f"CREATE TABLE {table}" in schema


def test_query_database_returns_rows_as_json(call):
    result = json.loads(call("query_database", sql="SELECT status, COUNT(*) AS n FROM leads GROUP BY status ORDER BY status"))
    assert {row["status"]: row["n"] for row in result["rows"]} == {
        "contacted": 3, "lost": 2, "meeting": 2, "new": 3, "replied": 2, "won": 2,
    }


def test_query_database_supports_joins_and_trailing_semicolon(call):
    result = json.loads(call(
        "query_database",
        sql="SELECT c.name FROM leads l JOIN companies c ON c.id = l.company_id WHERE l.status = 'won' ORDER BY c.name;",
    ))
    assert [row["name"] for row in result["rows"]] == ["Galway Bay Bakery", "Maple Ridge Dental"]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM leads",
        "UPDATE leads SET status = 'won'",
        "DROP TABLE leads",
        "SELECT 1; DROP TABLE leads",
        "WITH x AS (SELECT 1) DELETE FROM leads",
    ],
)
def test_query_database_cannot_modify_data(call, sql):
    assert call("query_database", sql=sql).startswith("Error:")
    assert json.loads(call("query_database", sql="SELECT COUNT(*) AS n FROM leads"))["rows"] == [{"n": 14}]


def test_query_database_reports_sql_errors_as_text(call):
    assert call("query_database", sql="SELECT nope FROM leads").startswith("Error: no such column")


def test_query_database_truncates_large_results(call):
    result = json.loads(call(
        "query_database",
        sql="SELECT a.id FROM activities a CROSS JOIN activities b",
    ))
    assert result["row_count"] == 50 and "truncated" in result["note"]


def test_calculate(call):
    assert call("calculate", expression="(14 - 2) / 14 * 100") == str((14 - 2) / 14 * 100)
    assert call("calculate", expression="__import__('os').getcwd()").startswith("Error:")


def test_file_tools_roundtrip(call):
    assert call("list_files") == "The workspace is empty."
    assert call("write_file", filename="reports/won.md", content="# Won leads\n").startswith("Saved")
    assert call("list_files") == "reports/won.md"
    assert call("read_file", filename="reports/won.md") == "# Won leads\n"


@pytest.mark.parametrize("filename", ["../secret.txt", "reports/../../secret.txt", "/etc/passwd"])
def test_file_tools_cannot_leave_the_workspace(call, tmp_path, filename):
    assert call("read_file", filename=filename).startswith("Error:")
    assert call("write_file", filename=filename, content="x").startswith("Error:")
    assert (tmp_path / "secret.txt").read_text() == "outside the workspace"
