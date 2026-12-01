# Task 2: n8n agent with a database

`lead_agent_workflow.json` is an n8n workflow with an **AI Agent** that answers questions about sales leads stored in **PostgreSQL** and can add and update records. Its other tools come from an **MCP server** through n8n's *MCP Client Tool* node. The LLM is reached through the OpenAI API shape: a local Ollama model by default, OpenAI by changing one credential.

Built and tested on **n8n 2.48.6** with **FastMCP 4.2** (MCP Python SDK 2.3).

## What is in the workflow

```
When chat message received ─────────────────────────┐
                                                     ├─► Lead Agent ─► Called via webhook? ─► Respond to Webhook
Webhook ─► Has question? ─► Normalize webhook input ─┘        │
                 └─► Respond 400                               │
                                                               ├── OpenAI Chat Model   (qwen2.5:7b on Ollama, or gpt-4o)
                                                               ├── Conversation Memory (per session)
                                                               ├── Tools (PostgreSQL nodes)
                                                               │     query_leads_database   SELECT, read-only role
                                                               │     add_company            INSERT
                                                               │     add_lead               INSERT
                                                               │     update_lead_status     UPDATE
                                                               └── MCP helper tools (MCP Client Tool ─► mcp_server/)
                                                                     calculate              exact arithmetic
                                                                     wikipedia_summary      background knowledge
```

| Tool | What the LLM supplies | Database role |
|------|-----------------------|---------------|
| `query_leads_database` | a whole SELECT statement | `leads_reader` (can only read) |
| `add_company` | name, industry, city, country, website | `leads_writer` |
| `add_lead` | company id, contact name, e-mail, source, interest, notes | `leads_writer` |
| `update_lead_status` | lead id, new status | `leads_writer` |

| `calculate`, `wikipedia_summary` (shown to the model as `MCP_helper_tools_calculate`, `MCP_helper_tools_wikipedia_summary`) | expression / topic | none: served by the MCP server |

The write tools use fixed SQL with bind parameters (`$1`, `$2`, ...), so the LLM supplies values only. Invalid values are rejected by the table's CHECK constraints, and the error text goes back to the agent.

## MCP server

`mcp_server/server.py` is a small **FastMCP 4** server with the agent's non-database tools. Docker Compose builds it as the `mcp-tools` service and serves it over Streamable HTTP at `http://mcp-tools:8000/mcp` (from your machine: `http://localhost:8000/mcp`). The *MCP helper tools* node in the workflow is an **MCP Client Tool**: it asks the server for its tool list and hands every tool to the agent, so a tool added to the server appears in n8n without touching the workflow.

Because it is a regular MCP server, other clients can use it too:

```powershell
cd mcp_server
uv sync
uv run pytest                                             # tests, through a real MCP session
npx @modelcontextprotocol/inspector uv run server.py      # MCP Inspector over stdio
```

## Database

`db/init/` is mounted into the PostgreSQL container and runs once, on the first start:

- `01_schema_and_seed.sql`: tables `companies`, `leads`, `activities` with 12 companies, 14 leads and 23 activities (fictional).
- `02_roles.sh`: creates `leads_reader` and `leads_writer` with the passwords from `.env`.

To reset the data: `docker compose down`, `docker volume rm ai-agents-assignment_leads_pg_data`, `docker compose up -d`.

## Setup

Start the stack first (see the [root README](../README.md)), then open <http://localhost:5678> and create the n8n owner account.

**1. Create three credentials** (*Credentials → Create credential*). Use exactly these names; if a node still shows a credential warning after the import, step 3 fixes it.

| Name | Type | Settings |
|------|------|----------|
| `LLM (OpenAI-compatible)` | OpenAI | For the local Ollama: API Key `ollama` (any text), Base URL `http://ollama:11434/v1`. For OpenAI: your API key, Base URL unchanged. |
| `Leads DB (read-only)` | Postgres | Host `postgres`, Database `leads`, User `leads_reader`, Password = `LEADS_READER_PASSWORD` from `.env`, Port `5432`, SSL `Disable` |
| `Leads DB (writer)` | Postgres | same, but User `leads_writer` and Password = `LEADS_WRITER_PASSWORD` |

**2. Import the workflow.** Create a new workflow, open the `⋯` menu, choose *Import from file* and select `lead_agent_workflow.json`.

**3. Check the credentials.** If a node shows a credential warning, open it and pick the credential from the list: *OpenAI Chat Model* → `LLM (OpenAI-compatible)`, *query_leads_database* → `Leads DB (read-only)`, the other three PostgreSQL tools → `Leads DB (writer)`. *MCP helper tools* needs no credential.

**4. Publish (activate) the workflow**, so the webhook and the hosted chat get their production URLs.

## Use

**Chat in the editor:** click *Open chat* at the bottom of the canvas.

**Hosted chat page:** open the *When chat message received* node and copy its *Chat URL*.

**Webhook:**

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:5678/webhook/lead-agent `
  -ContentType "application/json" `
  -Body '{"question": "Which leads are in status meeting, and at which companies?", "sessionId": "demo"}'
```

```json
{ "answer": "...", "sessionId": "demo" }
```

`sessionId` is optional. Requests with the same `sessionId` share conversation memory. A request without a non-empty `question` gets HTTP 400.

### Questions to try

- How many leads do we have in each status?
- Which companies have a Google rating below 4.2, and do we have a lead there?
- What percentage of our leads came from cold e-mail? (SQL + `calculate` over MCP)
- We have a lead in Galway. What is the city known for? (SQL + `wikipedia_summary` over MCP)
- Show the activity history for Harbour Lane Plumbing.
- Add a lead: Tom Reid at Sunnyside Auto Repair, tom@sunnysideauto.example.com, came from a referral, interested in a website redesign.
- Sean Gallagher replied to my e-mail, update his status.

## Notes

- The chat trigger is set to *public* so the hosted chat page works. Port 5678 is published on `127.0.0.1` only. Before exposing n8n to a network, turn on authentication in the chat trigger and the webhook.
- The model name is set in the *OpenAI Chat Model* node (`qwen2.5:7b`). If you change `OLLAMA_MODEL` in `.env`, or switch the credential to OpenAI (`gpt-4o`), change it there too. The node uses the chat completions API (*Use Responses API* is off), which is what Ollama's OpenAI-compatible endpoint serves.
- The exported JSON contains no keys or passwords: credentials are referenced by name only.
- `wikipedia_summary` needs internet access from the `mcp-tools` container.
- Conversation memory is kept in n8n's process memory and is lost when n8n restarts.
