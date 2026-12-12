# MCP Chat Assistant

A local command-line AI chat assistant built with the **Model Context Protocol (MCP)** and **Ollama**, enabling document context injection, MCP prompt commands, and local tool calling without paid APIs.

---

## Features

- **Interactive CLI (`prompt_toolkit`)**: Supports `@filename` document autocomplete and `/command` prompt autocomplete/autosuggestions.
- **Context Injection (`@filename`)**: Reads the full contents of mentioned documents via MCP resources (`docs://documents/{doc_id}`) and injects them directly into the prompt's `<context>` block (direct context injection, not vector-database RAG).
- **MCP Prompt Commands (`/format`, `/summarize`)**: Executes server-defined MCP prompts (`format`, `summarize`) against a target document ID.
- **Local MCP Tool Calling**: Converts MCP tool schemas (`read_doc_contents`, `edit_document`) into Ollama's `function` tool format, runs tool calls returned by Ollama through `MCPClient`, and feeds `role: "tool"` results back to the model until a final response is produced.
- **100% Local & Free**: Uses local Ollama inference (`OLLAMA_MODEL=llama3.1` by default) with no paid API keys.
- **Extensible Multi-Server Support**: Connect additional MCP servers by passing their script paths as arguments to `main.py`.

---

## Tech Stack

- **Language:** Python >= 3.10 (tested on Python 3.13)
- **Protocol:** Model Context Protocol (`mcp[cli]>=1.8.0,<2`) over `stdio`
- **Local LLM:** Ollama (`ollama>=0.6.0`, recommended model: `llama3.1` with tool-calling support)
- **CLI:** `prompt-toolkit>=3.0.51`
- **Config:** `python-dotenv>=1.1.0`
- **Testing & CI:** `pytest`, `pytest-asyncio`, GitHub Actions (`.github/workflows/tests.yml`)

---

## Prerequisites

1. **Python 3.10+** (Python 3.13 recommended)
2. **Ollama** installed and running locally ([https://ollama.com](https://ollama.com))
3. A tool-capable local Ollama model pulled:
   ```bash
   ollama pull llama3.1
   ```
   *(Requires ~4.9 GB disk space and ~6+ GB available RAM. `llama3.2` is a smaller ~2.0 GB alternative if RAM is limited.)*

---

## Setup

1. **Create and activate a virtual environment**

   On Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS/Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -e ".[dev]"
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env`:
   ```env
   OLLAMA_MODEL=llama3.1
   ```

---

## Running the App

Ensure Ollama is running (`http://localhost:11434`), then start the CLI using the `.venv` Python:

```powershell
.\.venv\Scripts\python.exe main.py
```

*(Optionally set `USE_UV=1` to launch `mcp_server.py` with `uv run`, or pass extra MCP server scripts as arguments: `.\.venv\Scripts\python.exe main.py extra_server.py`.)*

### Example Usage

- **Basic chat:**
  ```text
  > What is 2 + 2?
  ```
- **Context injection (`@filename`):**
  ```text
  > What does @deposition.md say?
  ```
- **MCP prompt commands (`/format`, `/summarize`):**
  ```text
  > /summarize deposition.md
  > /format plan.md
  ```
- **Tool calling:**
  ```text
  > Read deposition.md using the tool
  > In plan.md replace implementation with deployment, then show me the file
  ```

> **Note on storage:** `mcp_server.py` currently serves an in-memory dictionary of sample documents (`deposition.md`, `report.pdf`, `financials.docx`, `outlook.pdf`, `plan.md`, `spec.txt`). Edits made with `edit_document` persist only for the lifetime of that server session.

---

## Running Tests

Tests mock `ollama.chat` so the suite runs fast without requiring a running Ollama daemon or downloaded model:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

GitHub Actions automatically runs `pytest -v` on every push and pull request via [tests.yml](.github/workflows/tests.yml).

---

## Project Structure

```text
MCP-Chat-Assistant/
├── .github/
│   └── workflows/
│       └── tests.yml        # CI workflow running pytest on push/PR
├── core/
│   ├── __init__.py
│   ├── chat.py              # Multi-turn chat + Ollama tool-calling loop
│   ├── cli.py               # prompt_toolkit CLI UI, @ and / completion
│   ├── cli_chat.py          # @doc context injection and /command prompt handling
│   ├── ollama_service.py    # Ollama chat wrapper & message/tool-call helpers
│   └── tools.py             # MCP-to-Ollama tool schema conversion & execution
├── tests/
│   ├── test_cli_chat.py     # @mention parsing, /commands, completer/autosuggest tests
│   ├── test_mcp_server.py   # MCP tools, resources, and prompts tests
│   └── test_tool_calling.py # Mocked Ollama tool-calling loop tests with MCPClient
├── .env.example             # Example environment config (OLLAMA_MODEL=llama3.1)
├── main.py                  # Application entry point
├── mcp_client.py            # Async stdio MCP client
├── mcp_server.py            # FastMCP document server (tools, resources, prompts)
├── pyproject.toml           # Project metadata, dependencies, pytest config
└── README.md
```
