# AI Agents Assignment

Three solutions to a three-part AI-agents assignment. All of them run on a **local LLM (Ollama)**, so there are no API keys and no usage costs.

| # | Task | Solution | Folder |
|---|------|----------|--------|
| 1 | Python script that calls an LLM API, uses a tool and returns the result to the LLM | Tool-calling loop with a safe calculator | [`01-python-tool-calling/`](01-python-tool-calling/) |
| 2 | No-code agent that works with a database and tools | **n8n** workflow: AI Agent + PostgreSQL tools, reachable by chat and by webhook | [`02-n8n-lead-agent/`](02-n8n-lead-agent/) |
| 3 | Agent built with a framework, using tools | **LangGraph** custom workflow (router → agent ⇄ tools → reviewer) with tools served over **MCP** | [`03-langgraph-mcp-agent/`](03-langgraph-mcp-agent/) |

Tasks 2 and 3 share one theme: an assistant for a freelancer's **sales leads** (companies, leads, activities). The demo data is fictional and identical in both databases.

## Requirements

- Docker Desktop (Ollama, PostgreSQL and n8n run in containers)
- Python 3.11+ for tasks 1 and 3 (developed and tested on 3.13)
- About 6 GB of free RAM and 5 GB of disk for the default model, `qwen2.5:7b`

> **Speed:** Without GPU passthrough (this compose file does not configure any), Ollama in Docker runs on the CPU, and a 7B model may need tens of seconds per answer. Either set `OLLAMA_MODEL=qwen2.5:3b` in `.env`, or install Ollama natively (it supports more GPUs), remove the `ollama` services from the compose file and use `http://host.docker.internal:11434` as the Ollama URL in n8n.

## Quick start (Windows PowerShell)

```powershell
# 1. Configuration: set the three passwords in .env
Copy-Item .env.example .env
notepad .env

# 2. Start Ollama, PostgreSQL and n8n. The first start downloads the model (about 5 GB).
docker compose up -d
docker compose logs -f ollama-pull    # wait until it prints "success"

# 3. Python environment for tasks 1 and 3
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then:

```powershell
# Task 1
python 01-python-tool-calling\tool_calling.py "What is 15% of 2480, plus 12 squared?"

# Task 3
cd 03-langgraph-mcp-agent
python main.py "Which companies have a lead in status 'meeting'?"
python main.py          # interactive chat
```

Task 2 needs a few clicks in the n8n UI at <http://localhost:5678>: see [`02-n8n-lead-agent/README.md`](02-n8n-lead-agent/README.md).

On macOS/Linux use `cp`, `source .venv/bin/activate` and forward slashes.

## Repository layout

```
├── docker-compose.yml             Ollama + PostgreSQL + n8n
├── .env.example                   configuration template (copy to .env)
├── 01-python-tool-calling/
│   └── tool_calling.py            task 1
├── 02-n8n-lead-agent/
│   ├── lead_agent_workflow.json   task 2: the n8n workflow definition
│   └── db/init/                   PostgreSQL schema, demo data, least-privilege roles
├── 03-langgraph-mcp-agent/
│   ├── mcp_server/server.py       MCP server with 7 tools
│   ├── agent/                     LangGraph workflow, prompts, MCP client
│   ├── data/                      SQLite demo data
│   └── main.py                    command-line chat
├── scripts/generate_seed.py       generates both databases' seed files from one dataset
└── tests/                         automated tests (no LLM needed)
```

## Tests

```powershell
python -m pytest
```

The tests need neither Ollama nor Docker. A small fake Ollama server (`tests/fake_ollama.py`) plays the model with scripted replies, so the tests check the real code paths deterministically: the tool-calling loop, the MCP server over a real stdio session, and every route through the LangGraph workflow.

## What was verified, and how

| Area | Status |
|------|--------|
| Task 1 loop, calculator safety | Automated tests against the fake Ollama server |
| Task 3 MCP server (SQL, read-only guard, file sandbox, calculator) | Automated tests over a real MCP stdio session |
| Task 3 graph (routing, tool loop cap, reviewer retry, memory) | Automated tests with real MCP tools and the fake LLM |
| Task 3 Wikipedia tool | Automated tests with mocked HTTP only; **not run against the live Wikipedia API** |
| Task 2 workflow | Imported and executed in a real n8n 2.48.6 with a real PostgreSQL 16 and the fake LLM: both entry points, all four tools, memory, input validation, read-only enforcement |
| `docker-compose.yml` | Validated with `docker compose config`; **the stack itself was not started** in the development environment |
| Behaviour with a real model | **Not tested.** The development environment had no access to Ollama models. How reliably `qwen2.5:7b` picks tools and writes SQL has to be checked on your machine. |

## Design notes

- **Local LLM.** Every component talks to Ollama. The model is configurable (`OLLAMA_MODEL`), and it must support tool calling.
- **MCP instead of framework-specific tools (task 3).** The tools live in a standalone MCP server. The LangGraph agent loads them through `langchain-mcp-adapters`; any other MCP client could use the same server unchanged.
- **Least privilege for LLM-written SQL.** In n8n the free-form SELECT tool connects as a read-only database role, and writes go through fixed, parameterised statements. In task 3 the SQLite file is opened in read-only mode. A model that hallucinates a `DELETE` is stopped by the database, not by a prompt.
- **No `eval`.** Both calculators parse expressions into an AST and evaluate only whitelisted nodes.
- **No secrets in the repository.** Passwords come from `.env`, which is git-ignored.
