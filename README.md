# MCP Chat Assistant

[![Tests](https://github.com/Kuldeepkolage/MCP-Chat-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Kuldeepkolage/MCP-Chat-Assistant/actions/workflows/tests.yml)

A local command-line AI chat assistant combining the **Model Context Protocol (MCP)**, **RAG document retrieval (BM25 default + optional NumPy embedding index)**, **local Ollama tool calling**, and an **automated evaluation suite** — 100% local and free with no paid APIs. See [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md) for the full offline evaluation report.

---

## Architecture

```mermaid
flowchart TD
    User["User (prompt_toolkit CLI: core/cli.py)"] --> CliChat["CliChat (core/cli_chat.py)"]
    CliChat -->|"@file resource injection"| MCPClient["MCPClient (mcp_client.py)"]
    CliChat -->|"Chat.run()"| Router["Deterministic Router (core/router.py)"]
    Router -->|"No tools (direct / @file-only)"| Ollama["OllamaService (core/ollama_service.py)"]
    Router -->|"Tools attached (KB / doc intent)"| Ollama
    Ollama -->|"Tool calls + schema validation"| Tools["ToolManager (core/tools.py)"]
    Tools -->|"stdio JSON-RPC"| MCPClient
    MCPClient --> Server["MCP Server (mcp_server.py)"]
    Server --> DocTools["read_doc_contents / edit_document"]
    Server --> KBTool["search_knowledge_base"]
    KBTool --> Retriever["BM25Retriever / EmbeddingRetriever (rag/retriever.py)"]
```

### Key Components
- **Deterministic Intent Router (`core/router.py`, `core/chat.py`)**: Attaches MCP tools only when the query has knowledge-base or document intent. Greetings, general-knowledge questions, follow-ups, and `@filename`-only queries run without tool schemas (1 generation per turn), and duplicate `read_doc_contents` calls for already-injected `@filename` documents are blocked.
- **Context Injection (`@filename`)**: Reads the full document via MCP resource `docs://documents/{doc_id}` and injects it into `<context>` in the prompt (not vector RAG).
- **RAG Knowledge Base Tool (`search_knowledge_base`)**: Exposes `search_knowledge_base(query, top_k)` as an MCP tool backed by `BM25Retriever` (default, `rank-bm25`, with stopword removal, zero-score dropping, relative-score cutoff, and query-coverage gating) or `EmbeddingRetriever` (`ollama.embed` + NumPy cosine similarity, persisted to `data/index/`).
- **Local Tool Calling (`core/tools.py`, `core/chat.py`)**: Converts MCP tool schemas to Ollama `function` tool format, validates/coerces tool arguments (`top_k` coerced to `int` and clamped to `1..5`), restricts plain-text JSON fallback to whole-message JSON when tools were attached, and appends `role: "tool"` responses back into the model loop.
- **Timeout & Cancellation (`core/ollama_service.py`, `core/chat.py`)**: Uses streaming with an inactivity timeout (`OLLAMA_INACTIVITY_TIMEOUT`, default `60s`), overall request cap (`OLLAMA_TIMEOUT`, default `180s`), request-ID tracking, and history rollback on timeout/Ctrl+C.
- **Evaluations (`evals/`)**:
  - `evals/golden_dataset.jsonl`: **40** draft questions (**34** in-scope with source passages + **6** out-of-scope) over the committed `data/docs/` corpus.
  - `evals/retrieval_eval.py`: Computes `Hit Rate@1`, `Hit Rate@3`, `Hit Rate@5`, `MRR@5`, and `Out-of-Scope FP Rate` (runs **in CI** and locally, no LLM required).
  - `evals/answer_eval.py`: Runs full RAG (`retriever` + `OllamaService`) and checks keyword coverage, source citation, and out-of-scope refusal (**mocked in CI**; live model run is **local-only**).
  - `evals/smoke_eval.py`: Single-command live Ollama smoke suite for direct, `@file`, MCP read, and RAG turns.

---

## Measured Results (Verified)

### BM25 Retrieval (`evals.retrieval_eval`)
- **Tracked corpus (`10` PDFs, `131` chunks, `chunk_size=600`, `overlap=100`)**:
  - `Hit Rate@1`: `0.9706 (97.1%)` (up from `91.2%`)
  - `Hit Rate@3`: `0.9706 (97.1%)`
  - `Hit Rate@5`: `1.0000 (100.0%)`
  - `MRR@5`: `0.9765` (up from `0.9471`)
  - `Out-of-Scope FP Rate`: `0.3333 (33.3%)` (down from `100.0%` before filtering)
- **Full local corpus (`262` chunks, matching `mcp_server.py`)**:
  - `Hit Rate@1`: `0.8235 (82.4%)`, `Hit Rate@3`: `0.8824 (88.2%)`, `MRR@5`: `0.8480`, `Out-of-Scope FP Rate`: `0.3333 (33.3%)` (down from `100.0%`). *(Local `- Copy.pdf` files sort before canonical tracked names and win deduplication in `rag/loader.py`, accounting for the difference vs. the tracked corpus.)*
- CI enforces a regression gate of **`Hit Rate@3 >= 0.90`** on the tracked corpus in `tests/test_retrieval_eval.py`.

### Hardware & Direct Ollama Baseline (Dell Inspiron 15 3530, i7-1355U, 16 GB RAM, Intel Iris Xe Vulkan)
- `llama3.1:latest` (`5.3 GB`, context `4096`, `100% GPU`, `33/33` layers offloaded via `ggml-vulkan.dll`):
  - Direct Ollama (`"Write a two-sentence overview of TCP."`, `num_predict=64`): `load=43.95s` (cold), `prompt_eval=1.67s (19 tok)`, `eval=22.26s (64 tok, 2.88 tok/s)`, `total=68.05s`.
  - RAM: `15.69 GB` total, `8.13 GB` used (`7.57 GB` avail) before model load -> `15.11 GB` used (`0.58 GB` avail) after model load. Because available RAM dropped below `1.0 GB` after loading the `5.3 GB` model into shared memory, the multi-turn live app smoke run was halted by the safety guard.

---

## Adding Documents

1. Place `.md`, `.txt`, or text-extractable `.pdf` files into `data/docs/`.
   - `rag/loader.py` skips unsupported extensions (e.g. `.docx`), PDFs with `< 20` characters of extractable text (scanned PDFs), and exact-content duplicates.
   - Do **not** commit private/personal documents (`.gitignore` excludes unapproved files in `data/docs/` by default).

---

## Prerequisites & Setup

1. **Python 3.10+** (tested on **Python 3.13**)
2. **Ollama** installed and running locally ([https://ollama.com](https://ollama.com))
3. Pull a tool-capable local chat model:
   ```bash
   ollama pull llama3.1
   ```
4. Create `.venv` and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```
5. Copy `.env.example` to `.env`:
   ```env
   OLLAMA_MODEL=llama3.1
   RETRIEVER_TYPE=bm25
   OLLAMA_EMBED_MODEL=nomic-embed-text
   ```

---

## Running the App, Tests, and Evals

### Start Ollama with Vulkan GPU Offload (Windows)
```powershell
.\scripts\start_ollama_gpu.ps1
```
Verify GPU offload, RAM, and Vulkan log evidence:
```powershell
.\scripts\check_gpu.ps1
```

### Run the Interactive CLI App
```powershell
.\.venv\Scripts\python.exe main.py
```
Optional flags:
```powershell
.\.venv\Scripts\python.exe main.py --retriever bm25
.\.venv\Scripts\python.exe main.py --retriever embeddings
.\.venv\Scripts\python.exe main.py --no-concise
.\.venv\Scripts\python.exe main.py --no-stream
```
- **Answer length**: By default, answers are kept concise (~150 words with a `num_predict=256` ceiling); truncation appends a continue note. Disable via `--no-concise` or `CONCISE_ANSWERS=0` (or customize `OLLAMA_NUM_PREDICT`).
- **Streaming**: Tokens stream live in the CLI by default. Disable via `--no-stream` or `STREAM_OUTPUT=0`.
- **Debug verbosity**: `DEBUG_LLM=1` prints compact one-line events (route, tools, per-iteration timings, `turn_summary`); `DEBUG_LLM=2` also prints full message payloads and tool outputs.
- **Keep-alive**: Sends `keep_alive=10m` by default (overridable via `OLLAMA_KEEP_ALIVE`; server default is `5m`). Keeping `llama3.1` resident avoids ~`44s` cold reloads, while holding ~`5.3 GB` of shared RAM.
- **Retriever**: Defaults to `bm25` (zero extra model RAM). Enabling `--retriever embeddings` / `RETRIEVER_TYPE=embeddings` loads a second model (`nomic-embed-text`) into shared RAM and should be measured first on `16 GB` hosts.

### Wrapper Scripts (Run From Any Directory)
```powershell
.\scripts\run_tests.ps1       # Runs full fast offline pytest suite
.\scripts\run_evals.ps1       # Runs reproducible retrieval eval on approved tracked docs
.\scripts\run_live_smoke.ps1  # Checks Ollama on 127.0.0.1:11434 and runs 10-turn live smoke
```

### Run Unified Offline Evaluation Report
```powershell
.\.venv\Scripts\python.exe -m evals.run_all
```

### Run Fast Unit & Integration Suite (CI + Local)
Runs all offline/fake-model tests, the 25-item regression suite, and the retrieval `Hit Rate@3 >= 0.90` gate (`live_ollama` tests are skipped unless `RUN_LIVE_OLLAMA=1`):
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Run Retrieval Evals (CI + Local, No LLM Required)
```powershell
.\.venv\Scripts\python.exe -m evals.retrieval_eval
```

### Run Live Smoke Test (Local-Only, Requires Running Ollama + Pulled Model)
Runs the fixed 10-turn read-only smoke sequence with a `< 1 GB` available-RAM safety guard and writes `docs/live_smoke_results.md`:
```powershell
.\.venv\Scripts\python.exe scripts\live_smoke.py
```

## Known Limitations
- **Hardware speed floor**: ~`2.9–4.0 tok/s` for an 8B model (`llama3.1`) on Intel Iris Xe shared memory, plus ~`44s` cold model load.
- **Shared RAM pressure**: On a `16 GB` laptop, loading the `5.3 GB` model leaves `< 1 GB` free RAM if background apps/IDE are open; close heavy apps before live runs.
- **Small-model & lexical BM25 limits**: BM25 cannot disambiguate homonyms without semantic reranking (2/6 baseline out-of-scope queries still return hits and rely on the one-sentence abstention prompt); `llama3.1` 8B should not be trusted for unverified mental arithmetic.

---

## CI vs Local Coverage

| Check | Runs in GitHub CI (`.github/workflows/tests.yml`) | Runs Locally |
|---|---|---|
| `pytest -v` (unit, MCP server/client, mocked tool calling, mocked answer eval, deterministic embedding retriever, `Hit Rate@3 >= 0.90` gate) | Yes | Yes |
| `python -m evals.retrieval_eval` | Yes | Yes |
| Live Ollama chat / tool calling / `evals.answer_eval` / `OllamaEmbedder` | No (skipped — no Ollama on runner) | Yes (with local Ollama model pulled) |

---

## Project Structure

```text
MCP-Chat-Assistant/
├── .github/
│   └── workflows/
│       └── tests.yml                  # CI workflow: pytest + retrieval evals
├── core/
│   ├── __init__.py
│   ├── chat.py                        # Multi-turn chat + Ollama tool-calling loop
│   ├── cli.py                         # prompt_toolkit CLI UI & autocomplete
│   ├── cli_chat.py                    # @doc context injection & /command handling
│   ├── ollama_service.py              # Ollama chat wrapper & tool-call serialization
│   └── tools.py                       # MCP-to-Ollama tool schemas & execution
├── data/
│   └── docs/                          # Approved non-PII PDFs for RAG & evals
├── evals/
│   ├── __init__.py
│   ├── answer_eval.py                 # End-to-end RAG answer eval (local/mocked)
│   ├── golden_dataset.jsonl           # 40 DRAFT questions with source passages
│   └── retrieval_eval.py              # Hit Rate@1/3/5 & MRR evaluator
├── rag/
│   ├── __init__.py
│   ├── chunker.py                     # Overlapping chunker with source & offsets
│   ├── loader.py                      # .md/.txt/.pdf loader (skips scanned PDFs)
│   └── retriever.py                   # Retriever ABC, BM25Retriever, EmbeddingRetriever
├── tests/
│   ├── test_answer_eval.py
│   ├── test_cli_chat.py
│   ├── test_embedding_retriever.py
│   ├── test_mcp_server.py
│   ├── test_rag_loader_chunker.py
│   ├── test_rag_retriever.py
│   ├── test_retrieval_eval.py
│   └── test_tool_calling.py
├── .env.example
├── .gitignore
├── main.py
├── mcp_client.py
├── mcp_server.py
├── pyproject.toml
├── README.md
└── uv.lock
```
