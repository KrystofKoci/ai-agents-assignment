# Task 3: LangGraph agent with MCP tools

A lead assistant built with **LangGraph** (LangChain) as a custom workflow. Its tools are not LangChain tools: they are served by a standalone **MCP server** and loaded over the Model Context Protocol. The LLM is reached through the OpenAI API shape (`langchain-openai`): a local Ollama model by default, OpenAI by changing `.env`. The project is managed with [uv](https://docs.astral.sh/uv/).

## The workflow

```mermaid
graph TD;
    START([start]) --> router;
    router -. "route = direct" .-> direct_answer;
    router -. "route = tools" .-> agent;
    agent -. "tool calls" .-> tools;
    tools --> agent;
    agent -. "draft answer" .-> reviewer;
    reviewer -. "rejected (max 1x)" .-> agent;
    reviewer -. "approved" .-> END([end]);
    direct_answer --> END;
```

| Node | Role |
|------|------|
| `router` | Classifies the message with structured output: does it need tools, or is it small talk? |
| `direct_answer` | Answers small talk without tools. |
| `agent` | The LLM with all MCP tools bound. Decides which tool to call next. |
| `tools` | Executes the requested MCP tool calls. |
| `reviewer` | Checks the draft against the question and the tool results. A rejected draft goes back to the agent with feedback, once. |

Safety limits: at most 6 tool rounds per turn (after that the model is called without tools and has to answer), and at most 1 reviewer retry. If the router or the reviewer returns invalid JSON, the turn continues (route `tools`, review skipped).

## The MCP server

`mcp_server/server.py` (**FastMCP 4**, stdio transport) exposes 7 tools:

| Tool | Purpose |
|------|---------|
| `describe_database` | CREATE TABLE statements of the leads database |
| `query_database` | one read-only SELECT against SQLite, up to 50 rows, returned as JSON |
| `calculate` | arithmetic without `eval` |
| `wikipedia_summary` | short summary of a Wikipedia article (needs internet access) |
| `list_files`, `read_file`, `write_file` | text files inside `workspace/` only |

The database is opened with SQLite's `mode=ro`, so writes fail at the database level. File paths are resolved and refused when they point outside `workspace/`.

The agent starts the server as a child process and keeps one MCP client open (`agent/mcp_tools.py`). The client is FastMCP's `Client`: it asks the server for its tool list and wraps every tool as a LangChain tool that forwards the call, so a tool added to the server reaches the agent without changing the agent. Because it is a regular MCP server, other clients can use it too, for example the MCP Inspector:

```powershell
npx @modelcontextprotocol/inspector uv run mcp_server/server.py
```

## Run

```powershell
Copy-Item .env.example .env      # macOS/Linux: cp .env.example .env
uv sync
uv run main.py "How many leads are in each status?"
uv run main.py                 # interactive chat with memory
uv run main.py --quiet "..."   # only the final answer
```

The default `.env` points at a local Ollama (`http://localhost:11434/v1`, model `qwen2.5:7b`): it must be running with the model pulled (see the [root README](../README.md)). For OpenAI, put your key and `OPENAI_MODEL=gpt-4o` into `.env` and leave `OPENAI_BASE_URL` empty.

The first run creates `data/leads.db` from `data/seed.sql`. Recreate it with `uv run data/init_db.py --force`.

Without `--quiet` every step is printed. A run looks like this (the wording of the answer depends on the model):

```
  [router]   route = tools
  [agent]    calls query_database({'sql': "SELECT c.name, l.contact_name FROM leads l JOIN companies c ON c.id = l.company_id WHERE l.status = 'meeting'"})
  [tool]     query_database -> {"row_count": 2, "rows": [{"name": "Harbour Lane Plumbing", "contact_name": "Oliver Hartley"}, {"name": "Kavarna U Dvou Kocek", "contact_name": "Jana Kralova"}]}
  [agent]    draft answer ready
  [reviewer] approved
Two leads are in the meeting stage: Oliver Hartley (Harbour Lane Plumbing) and Jana Kralova (Kavarna U Dvou Kocek).
```

### Questions to try

- Which companies have a lead in status "meeting"?
- What percentage of our leads came from cold e-mail? (SQL + calculator)
- What is Galway known for? We have a lead there. (SQL + Wikipedia)
- Write a short follow-up e-mail for Miguel Santos and save it as `followup-miguel.md`. (SQL + file)
- Hi, what can you do? (direct route, no tools)

## Configuration

Set in `.env` (or as environment variables). With Ollama, tool schemas and tool results need a larger context window than its default: the compose file in the repository root sets `OLLAMA_CONTEXT_LENGTH=8192` for that.

| Variable | Default | Meaning |
|----------|---------|---------|
| `OPENAI_API_KEY` | none | API key; for Ollama any non-empty text |
| `OPENAI_BASE_URL` | none (OpenAI) | base URL of an OpenAI-compatible API, e.g. `http://localhost:11434/v1` |
| `OPENAI_MODEL` | `gpt-4o` | model with tool-calling and structured-output support |
| `LEADS_DB_PATH` | `data/leads.db` | SQLite database |
| `WORKSPACE_DIR` | `workspace` | folder for the file tools |

## Files

```
agent/graph.py       the workflow: state, nodes, edges
agent/prompts.py     system prompts for router, agent, reviewer
agent/mcp_tools.py   MCP client: starts the server, wraps its tools for LangGraph
agent/config.py      settings (.env) and limits
mcp_server/server.py the MCP server
data/seed.sql        demo data (generated by ../scripts/generate_seed.py)
data/init_db.py      builds data/leads.db
main.py              command-line chat
pyproject.toml       uv project (langgraph, langchain-openai, fastmcp, python-dotenv)
.env.example         configuration template
```
