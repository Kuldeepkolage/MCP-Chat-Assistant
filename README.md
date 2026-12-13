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
- **Context Injection & MCP Doc Tools (`@filename`, `mcp_server.py`)**: `read_doc_contents`, `edit_document`, and `docs://documents/{doc_id}` operate on `mcp_server.py`'s **in-memory `docs` dictionary** (`deposition.md`, `report.pdf`, `financials.docx`, `outlook.pdf`, `plan.md`, `spec.txt`), leaving real disk files untouched.
- **RAG Knowledge Base Tool (`search_knowledge_base`)**: Searches documents loaded from `data/docs` using `BM25Retriever` (default, `rank-bm25`, with stopword removal, zero-score dropping, relative-score cutoff, query-coverage gating, and line-start numbered-item extraction) or `EmbeddingRetriever` (`ollama.embed` + NumPy cosine similarity, persisted to `data/index/`).
- **Local Tool Calling (`core/tools.py`, `core/chat.py`)**: Converts MCP tool schemas to Ollama `function` tool format, validates/coerces tool arguments (`top_k` coerced to `int` and clamped to `1..5`), restricts plain-text JSON fallback to whole-message JSON when tools were attached, and appends `role: "tool"` responses back into the model loop.
- **Timeout & Cancellation (`core/ollama_service.py`, `core/chat.py`)**: Uses streaming with an inactivity timeout (`OLLAMA_INACTIVITY_TIMEOUT`, default `60s`), overall request cap (`OLLAMA_TIMEOUT`, default `180s`), request-ID tracking, and history rollback on timeout/Ctrl+C.
- **Evaluations (`evals/`)**:
  - `evals/golden_dataset.jsonl`: **60** questions (**40** tuned-era baseline + **20** held-out `post_tuning`, including **6** in-scope + **2** out-of-scope numbered-item queries) over the committed `10`-PDF `data/docs/` corpus.
  - `evals/retrieval_eval.py`: Computes `Hit Rate@1`, `Hit Rate@3`, `Hit Rate@5`, `MRR@5`, and `Out-of-Scope FP Rate` (runs **in CI** and locally, no LLM required).
  - `evals/answer_eval.py`: Runs full RAG (`retriever` + `OllamaService`) and checks keyword coverage, source citation, and out-of-scope refusal (**mocked in CI**; live model run is **local-only**).
  - `evals/run_all.py`: Generates [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md) offline while preserving complete live smoke latency tables.

---

## What It Can and Cannot Do

### Verified Live (`docs/live_smoke_results.md` `2026-12-13 23:01:39` & `22:30:57`, plus Manual Sessions)
- Greetings, general-knowledge questions (DNS, capital of Japan, Markov Decision Process from model knowledge by design), and in-session follow-ups (`"Explain it with an example"`).
- `@filename` document context injection (`@deposition.md`), `/summarize` without id, and fresh-session isolation (no cross-session history).
- Deterministic `0`-gen verbatim `Read deposition.md`, `0`-gen `@does_not_exist.md` missing-doc reply, `0`-gen real-time weather refusal, and `0`-gen bare `continue` guard after complete replies (`23:01:39` Turn 10).
- Numbered-item lookup (`"What does question 8 in my question bank ask?"` -> diabetes test question, `23:01:39` Turn 11), knowledge-base RAG (`Bayes' theorem` grounded, `cooking pasta` abstention), and `llama3.1` inference on Intel Iris Xe Vulkan (`4.39–5.08 tok/s` in `23:01:39`, `100% GPU`, `33/33` layers offloaded, available RAM `10.01 GB -> 0.95 GB` after load).

### Verified by Tests Only (Offline / Fake-Model Suite, Needs Live Re-Run)
- `edit_document` safety (`old_str` empty/whitespace/missing/ambiguous rejected without modifying document) and deterministic `Edit failed:` / `Confirmed edit` reporting.
- Deterministic `0`-gen pure-append path (`Add the line "Reviewed." to deposition.md`).
- Tool scoping per route (`kb_intent` -> `search_knowledge_base` only; `doc_intent` -> `read_doc_contents` + `edit_document` only) and compound edit+read routing.
- Deterministic `0`-gen memory-honesty guard (`"store this in your memory"` / `"what did I tell you last time"`).
- Multi-iteration `eval_count >= num_predict` truncation note, deterministic practice-questions note, merged per-file `Sources:` omitted from history, `14/14` dry-run smoke script with corrupt-edit checks, and **CLI token streaming + mid-generation Ctrl+C** (not yet verified live).

### Limitations
- **8B model instruction following**: `llama3.1` 8B can ignore prompt-only instructions and should not be trusted for unverified arithmetic.
- **Keyword routing**: General questions use model knowledge unless you say `"my knowledge base"`, `"question bank"`, or name a document.
- **Lexical BM25 matching**: Matches words, not meaning; `21.4%` (`3/14`) out-of-scope combined queries still return lexical hits.
- **Text PDFs only**: Scanned image PDFs (`< 20` extractable chars) are skipped.
- **Hardware & RAM floor**: ~`4.39–5.08 tok/s` warm on Intel Iris Xe Vulkan (`2.88 tok/s` cold baseline); loading `llama3.1` (`5.3 GB`) drops available RAM from `10.01 GB` to `0.95 GB` (~`1 GB` RAM headroom on `16 GB` shared memory).
- **No persistent memory**: Only sees the current session's conversation.
- **Command line only**: Interactive terminal UI (`prompt_toolkit`), no web GUI.

---

## Measured Results (Verified)

### BM25 Retrieval (`evals.retrieval_eval`)
- **Tracked corpus (`10` PDFs, `131` chunks, `chunk_size=600`, `overlap=100`)**:
  - **Baseline (`40q`, 34 in / 6 out)**: `Hit@1=97.1%`, `Hit@3=97.1%`, `Hit@5=100.0%`, `MRR@5=0.9765`, `Out-of-Scope FP=33.3%`.
  - **Post-tuning (`20q`, 12 in / 8 out)**: `Hit@1/3=91.7%` strict (`100.0%` `near_dup_accepted`), `Hit@5=100.0%`, `MRR@5=0.9333` (`1.0000`), `Out-of-Scope FP=12.5%` (including `numbered_item` `6/6` = `100.0%`, small set, same author as the fix, `added_after_tuning`).
  - **Combined (`60q`, 46 in / 14 out)**: `Hit@1/3=95.7%` strict (`97.8%` `near_dup_accepted`), `Hit@5=100.0%`, `MRR@5=0.9652` (`0.9826`), `Out-of-Scope FP=21.4%`.
- **Full local corpus (`262` chunks, `--local` flag, local-only / not reproducible)**:
  - Baseline `40q`: `Hit@1=82.4%`, `Hit@3=88.2%`, `MRR@5=0.8480`, `Out-of-Scope FP=33.3%`. *(Local `- Copy.pdf` files sort before canonical tracked names and win deduplication in `rag/loader.py`.)*
- CI enforces a regression gate of **`Hit Rate@3 >= 0.90`** on the tracked corpus in `tests/test_retrieval_eval.py`.
- **Offline fast suite (`pytest -v`)**: **`125 passed, 1 skipped`** (`test_live_answer_eval_with_ollama` skipped without `--run-live`).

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

### How to Run a Live Session (RAM Guidance)
Loading `llama3.1` (`5.3 GB`, context `4096`) uses ~`6.7 GB` of shared memory on a `16 GB` host:
1. Check free RAM and top memory consumers first:
   ```powershell
   .\scripts\ram_report.ps1
   ```
2. Close Chrome, IDEs, and heavy background apps so at least **`8 GB`** RAM is available before starting.
3. Start Ollama with GPU offload (`.\scripts\start_ollama_gpu.ps1`), verify with `.\scripts\check_gpu.ps1`, then run `.\.venv\Scripts\python.exe main.py` or `.\scripts\run_live_smoke.ps1` (pass `--ram-guard-gb 0.3` if your host only leaves ~`0.4–0.9 GB` free after load).

### Wrapper Scripts (Run From Any Directory)
```powershell
.\scripts\ram_report.ps1      # Read-only RAM + top-15 processes report
.\scripts\run_tests.ps1       # Runs full fast offline pytest suite
.\scripts\run_evals.ps1       # Runs retrieval eval + regenerates docs/EVAL_REPORT.md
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
Runs the fixed 10-turn read-only smoke sequence with a `< 1 GB` available-RAM safety guard (writes `docs/live_smoke_results.md` only when all `10/10` turns complete, `docs/live_smoke_partial.md` on abort, and archives every run under `logs/smoke/`):
```powershell
.\.venv\Scripts\python.exe scripts\live_smoke.py
```

## Known Limitations
- **Hardware speed floor**: ~`4–6 tok/s` warm (`2.88 tok/s` in the 64-token cold baseline) for an 8B model (`llama3.1`) on Intel Iris Xe shared memory, plus ~`26–44s` cold model load.
- **Shared RAM pressure**: On a `16 GB` laptop, loading the `5.3 GB` model leaves ~`1 GB` or less free RAM if Chrome/IDE are open; close heavy apps before live runs.
- **Small-model & lexical BM25 limits**: BM25 cannot disambiguate homonyms or bare numbered items (`"question 8"` / `"Q8"`) without semantic reranking (`3/12` combined out-of-scope queries still return hits and rely on the one-sentence abstention prompt); `llama3.1` 8B should not be trusted for unverified mental arithmetic.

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
