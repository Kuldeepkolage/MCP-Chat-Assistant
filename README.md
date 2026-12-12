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
- **Context Injection (`@filename`)**: Reads the full document via MCP resource `docs://documents/{doc_id}` and injects it into `<context>` in the prompt (not vector RAG).
- **RAG Knowledge Base Tool (`search_knowledge_base`)**: Exposes `search_knowledge_base(query, top_k)` as an MCP tool backed by `BM25Retriever` (default, `rank-bm25`) or `EmbeddingRetriever` (`ollama.embed` + NumPy cosine similarity, persisted to `data/index/`).
- **Local Tool Calling (`core/tools.py`, `core/chat.py`)**: Converts MCP tool schemas to Ollama `function` tool format, executes tool calls via `MCPClient`, and appends `role: "tool"` responses back into the model loop.
- **Evaluations (`evals/`)**:
  - `evals/golden_dataset.jsonl`: **40** draft questions (**34** in-scope with source passages + **6** out-of-scope) over the committed `data/docs/` corpus.
  - `evals/retrieval_eval.py`: Computes `Hit Rate@1`, `Hit Rate@3`, `Hit Rate@5`, and `MRR@5` (runs **in CI** and locally, no LLM required).
  - `evals/answer_eval.py`: Runs full RAG (`retriever` + `OllamaService`) and checks keyword coverage, source citation, and out-of-scope refusal (**mocked in CI**; live model run is **local-only**).

---

## Measured Results (Verified)

### BM25 Retrieval Baseline (`evals.retrieval_eval`)
Measured on the committed `data/docs/` corpus (**10** PDF documents, **131** chunks with `chunk_size=600`, `overlap=100`) and `evals/golden_dataset.jsonl` (**34** in-scope + **6** out-of-scope = **40** questions):

| Metric | Measured Value |
|---|---:|
| Hit Rate@1 | 0.9118 (91.2%) |
| Hit Rate@3 | 0.9706 (97.1%) |
| Hit Rate@5 | 1.0000 (100.0%) |
| MRR@5 | 0.9471 |

| Question Type | Count | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|---:|
| comparison | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| factual | 18 | 0.889 | 0.944 | 1.000 | 0.928 |
| list | 5 | 0.800 | 1.000 | 1.000 | 0.900 |
| numeric | 10 | 1.000 | 1.000 | 1.000 | 1.000 |

- CI enforces a regression gate of **`Hit Rate@3 >= 0.90`** in `tests/test_retrieval_eval.py`.
- **Not yet measured live:** `evals/answer_eval.py` against a live Ollama model and `EmbeddingRetriever` against a pulled Ollama embedding model have been verified with mocked/deterministic tests only.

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

### Run Unit & Integration Tests (CI + Local)
Runs all offline/mocked tests plus the retrieval `Hit Rate@3 >= 0.90` gate (`live_ollama` tests are skipped unless `RUN_LIVE_OLLAMA=1`):
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Latest measured suite result: **`40 passed, 1 skipped`**.

### Run Retrieval Evals (CI + Local, No LLM Required)
```powershell
.\.venv\Scripts\python.exe -m evals.retrieval_eval
```

### Run Live Answer Evals (Local-Only, Requires Running Ollama + Pulled Model)
```powershell
.\.venv\Scripts\python.exe -m evals.answer_eval
```
Or enable the live pytest marker locally:
```powershell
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
