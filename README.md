# MCP Chat Assistant

A local command-line AI chat assistant combining the **Model Context Protocol (MCP)**, **RAG document retrieval (BM25 + NumPy embedding index)**, **local Ollama tool calling**, and an **automated evaluation suite** — 100% local and free with no paid APIs.

---

## Architecture

```text
User (prompt_toolkit CLI: core/cli.py)
  │
  ├── @filename ──► MCP Resource context injection (core/cli_chat.py)
  ├── /command  ──► MCP Prompt templates (/format, /summarize)
  └── Chat + Tool Loop (core/chat.py + core/ollama_service.py)
          │
          ▼  (stdio JSON-RPC via mcp_client.py)
     MCP Server (mcp_server.py)
       ├── Tools: read_doc_contents, edit_document, search_knowledge_base
       ├── Resources: docs://documents, docs://documents/{doc_id}
       ├── Prompts: format, summarize
       └── RAG Pipeline (rag/)
             ├── loader.py    (.md, .txt, .pdf via pypdf; skips scanned/empty PDFs)
             ├── chunker.py   (overlapping character chunks with source & offsets)
             └── retriever.py (Retriever ABC: BM25Retriever or EmbeddingRetriever)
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

### Run the Interactive CLI App
```powershell
.\.venv\Scripts\python.exe main.py
```
Optional retriever flag (overrides `RETRIEVER_TYPE`):
```powershell
.\.venv\Scripts\python.exe main.py --retriever bm25
.\.venv\Scripts\python.exe main.py --retriever embeddings
```

### Run Fast Unit & Integration Suite (CI + Local)
Runs all offline/fake-model tests, the 25-item regression suite, and the retrieval `Hit Rate@3 >= 0.90` gate (`live_ollama` tests are skipped unless `RUN_LIVE_OLLAMA=1`):
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Latest measured fast suite result: **`69 passed, 1 skipped`**.

### Run Retrieval Evals (CI + Local, No LLM Required)
```powershell
.\.venv\Scripts\python.exe -m evals.retrieval_eval
```

### Run Live Smoke Set (Local-Only, Requires Running Ollama + Pulled Model)
```powershell
.\.venv\Scripts\python.exe -m evals.smoke_eval
```
Or run live answer evals / pytest live marker:
```powershell
.\.venv\Scripts\python.exe -m evals.answer_eval
$env:RUN_LIVE_OLLAMA="1"; .\.venv\Scripts\python.exe -m pytest -v -m live_ollama
```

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
