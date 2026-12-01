# AI Agents Assignment

Three solutions to a three-part AI-agents assignment. All of them talk to the LLM through the OpenAI API shape and default to a **local model (Ollama)**, so no paid API key is needed; switching to OpenAI (`gpt-4o`) is a change in `.env` (tasks 1 and 3) or in one n8n credential (task 2).

| # | Task | Solution | Folder |
|---|------|----------|--------|
| 1 | Python script that calls an LLM API, uses a tool and returns the result to the LLM | **OpenAI SDK** tool-calling loop with a safe calculator, managed with **uv** | [`01-python-tool-calling/`](01-python-tool-calling/) |
| 2 | No-code agent that works with a database and tools | **n8n** workflow: AI Agent + PostgreSQL tools + tools from an **MCP server** (MCP Client Tool), reachable by chat and by webhook | [`02-n8n-lead-agent/`](02-n8n-lead-agent/) |
| 3 | Agent built with a framework, using tools | **LangGraph** custom workflow (router → agent ⇄ tools → reviewer) with tools served over **MCP** (FastMCP), managed with **uv** | [`03-langgraph-mcp-agent/`](03-langgraph-mcp-agent/) |

Tasks 2 and 3 share one theme: an assistant for a freelancer's **sales leads** (companies, leads, activities). The demo data is fictional and identical in both databases.

## Requirements

- Docker Desktop (Ollama, PostgreSQL, the task 2 MCP server and n8n run in containers)
- Python 3.11+ and [uv](https://docs.astral.sh/uv/) for tasks 1 and 3 (developed and tested on Python 3.13)
- About 6 GB of free RAM and 5 GB of disk for the default model, `qwen2.5:7b`

> **Speed:** Without GPU passthrough (this compose file does not configure any), Ollama in Docker runs on the CPU, and a 7B model may need tens of seconds per answer. Either set `OLLAMA_MODEL=qwen2.5:3b` in `.env`, or install Ollama natively (it supports more GPUs), remove the `ollama` services from the compose file and use `http://host.docker.internal:11434` as the Ollama URL in n8n.

## Quick start (Windows PowerShell)

```powershell
# 1. Configuration: set the three passwords in .env
Copy-Item .env.example .env
notepad .env

# 2. Start Ollama, PostgreSQL, the MCP server and n8n. The first start downloads the model (about 5 GB).
docker compose up -d
docker compose logs -f ollama-pull    # wait until it prints "success"
```

Then:

```powershell
# Task 1 (uv project with its own .env - see 01-python-tool-calling/README.md)
cd 01-python-tool-calling
Copy-Item .env.example .env       # defaults to the local Ollama; or put an OpenAI key + gpt-4o there
uv sync
uv run tool_calling.py "What is 15% of 2480, plus 12 squared?"
cd ..

# Task 3 (uv project with its own .env - see 03-langgraph-mcp-agent/README.md)
cd 03-langgraph-mcp-agent
Copy-Item .env.example .env
uv sync
uv run main.py "Which companies have a lead in status 'meeting'?"
uv run main.py          # interactive chat
cd ..
```

Task 2 needs a few clicks in the n8n UI at <http://localhost:5678>: see [`02-n8n-lead-agent/README.md`](02-n8n-lead-agent/README.md).

On macOS/Linux use `cp` instead of `Copy-Item`.

## Repository layout

```
├── docker-compose.yml             Ollama + PostgreSQL + MCP server + n8n
├── .env.example                   configuration template (copy to .env)
├── 01-python-tool-calling/
│   ├── tool_calling.py            task 1
│   ├── pyproject.toml, uv.lock    uv project (openai, python-dotenv)
│   └── .env.example               OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
├── 02-n8n-lead-agent/
│   ├── lead_agent_workflow.json   task 2: the n8n workflow definition
│   ├── mcp_server/                FastMCP server (calculate, wikipedia_summary), uv project + Dockerfile
│   └── db/init/                   PostgreSQL schema, demo data, least-privilege roles
├── 03-langgraph-mcp-agent/
│   ├── mcp_server/server.py       MCP server (FastMCP) with 7 tools
│   ├── agent/                     LangGraph workflow, prompts, MCP client
│   ├── pyproject.toml, uv.lock    uv project (langgraph, langchain-openai, fastmcp)
│   ├── data/                      SQLite demo data
│   └── main.py                    command-line chat
├── scripts/generate_seed.py       generates both databases' seed files from one dataset
└── tests/                         automated tests (no LLM needed)
```

## Tests

```powershell
uv run --project 03-langgraph-mcp-agent pytest          # tasks 1 and 3, from the repository root
cd 02-n8n-lead-agent\mcp_server; uv run pytest          # the task 2 MCP server
```

The tests need neither an API key, nor Ollama, nor Docker. A small fake OpenAI-compatible server (`tests/fake_openai.py`) plays the model with scripted replies, so the tests check the real code paths deterministically: the tool-calling loop, the MCP server over a real stdio session, and every route through the LangGraph workflow.

## What was verified, and how

| Area | Status |
|------|--------|
| Task 1 loop, calculator safety | Automated tests against the fake OpenAI server |
| Task 3 MCP server (SQL, read-only guard, file sandbox, calculator) | Automated tests over a real MCP stdio session |
| Task 3 graph (routing, tool loop cap, reviewer retry, memory) | Automated tests with real MCP tools and the fake LLM |
| Task 3 Wikipedia tool | Automated tests with mocked HTTP only; **not run against the live Wikipedia API** |
| Task 2 workflow | Imported, published and executed in a real n8n 2.48.6 with a real PostgreSQL 16, the real MCP server and a fake OpenAI-compatible LLM: webhook entry, SQL tool, MCP tool call and MCP tool error, input validation. The chat entry, the write tools and memory were exercised on the earlier (pre-MCP) version only |
| Task 2 MCP server | Automated tests through a real MCP session (`uv run pytest` in `mcp_server/`), plus a call from the MCP JS SDK 1.32 that n8n bundles. Wikipedia is tested with mocked HTTP only. **The Docker image was not built** in the development environment |
| `docker-compose.yml` | Validated with `docker compose config`; **the stack itself was not started** in the development environment |
| Behaviour with a real model | **Not tested.** The development environment had no access to OpenAI or Ollama models. How reliably `gpt-4o` / `qwen2.5:7b` picks tools and writes SQL has to be checked on your machine. |

## Design notes

- **One API shape, any provider.** Task 1 uses the OpenAI SDK; with `OPENAI_BASE_URL` it talks to Ollama's OpenAI-compatible endpoint (or LM Studio, OpenRouter...) unchanged. Task 2 uses n8n's OpenAI Chat Model node the same way (credential base URL `http://ollama:11434/v1`). Task 3 uses `langchain-openai` (`ChatOpenAI`) with the same three `.env` variables as task 1. Every model must support tool calling.
- **MCP instead of framework-specific tools (tasks 2 and 3).** In task 2 the non-database tools live in a FastMCP server that n8n consumes through its MCP Client Tool node. In task 3 the tools live in a standalone FastMCP server. The LangGraph agent lists them with an MCP client and wraps each one as a LangChain tool; any other MCP client could use the same server unchanged.
- **Least privilege for LLM-written SQL.** In n8n the free-form SELECT tool connects as a read-only database role, and writes go through fixed, parameterised statements. In task 3 the SQLite file is opened in read-only mode. A model that hallucinates a `DELETE` is stopped by the database, not by a prompt.
- **No `eval`.** Both calculators parse expressions into an AST and evaluate only whitelisted nodes.
- **No secrets in the repository.** Passwords come from `.env`, which is git-ignored.
