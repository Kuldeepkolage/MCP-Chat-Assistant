# Phase 0 Audit Mapping (`MCP-Chat-Assistant`)

Branch: `fix/orchestration-audit`  
Baseline Test Suite (`pytest -v`): **49 passed, 1 skipped** (`test_live_answer_eval_with_ollama` skipped because `RUN_LIVE_OLLAMA != "1"`) in 46.06s.  
Baseline Retrieval Eval (`python -m evals.retrieval_eval`): `Hit Rate@1 = 0.9118 (91.2%)`, `Hit Rate@3 = 0.9706 (97.1%)`, `Hit Rate@5 = 1.0000 (100.0%)`, `MRR@5 = 0.9471` on 34 in-scope questions (6 out-of-scope questions in `golden_dataset.jsonl` were ignored).  
Baseline Ollama GPU Check (`OLLAMA_IGPU_ENABLE=1`, `OLLAMA_VULKAN=1`): `ollama ps` shows `llama3.1:latest` at **`100% GPU`** (`5.3 GB`, context `4096`, runner `llamacpp`); `"Write a two-sentence overview of TCP."` produced `82` tokens in `37.28s` eval (`2.2 tok/s`, `75.65s` total including cold load).

---

## Problem-by-Problem Root Cause Mapping (P1–P7)

### P1. Over-eager tool calling
- **Location**:
  - `core/chat.py`: `Chat.run` (lines 42–109, specifically line 49 `tools = await ToolManager.get_all_tools(self.clients)` and lines 56–64 passing `tools=tools` on every call)
  - `core/chat.py`: `DEFAULT_SYSTEM_PROMPT` (lines 9–15)
  - `core/cli_chat.py`: `CliChat._process_query` (lines 83–107)
- **Confirmed Root Cause**:
  `Chat.run` unconditionally fetches all MCP tools and attaches `tools=tools` to every `self.llm_service.chat(...)` call, including greetings, general-knowledge questions, follow-ups, and `@file` queries whose full document content was already injected into `<context>` by `CliChat._process_query`. Relying solely on `DEFAULT_SYSTEM_PROMPT` and `<context>` instructions is insufficient because `llama3.1` still invokes `search_knowledge_base` or `read_doc_contents` when tool schemas are attached, triggering a second generation per turn.
- **Hypothesis Check**: **Confirmed.**

### P2. Text JSON executed as a tool call
- **Location**:
  - `core/chat.py`: `Chat.run` (lines 73–82)
  - `core/tools.py`: `ToolManager.extract_tool_calls_from_content` (lines 88–153)
  - `tests/test_tool_calling.py`: `test_chat_executes_real_captured_json_in_content_tool_call` (lines 123–157)
- **Confirmed Root Cause**:
  When native `tool_calls` from Ollama are empty (`self.llm_service.get_tool_calls(response)` returns `[]`), `Chat.run` (lines 74–78) calls `ToolManager.extract_tool_calls_from_content(...)`, which scans plain assistant text for `{...}` JSON blocks matching a tool name and schema, attaches them to `self.messages[-1]["tool_calls"]`, and executes them as tool calls.
- **Hypothesis Check**: **Confirmed.**

### P3. Weak retrieval & eval mismatch
- **Location**:
  - `rag/retriever.py`: `BM25Retriever.search` (lines 52–72), `_tokenize` (lines 32–33), `create_retriever` (lines 198–218)
  - `mcp_server.py`: `get_retriever` (lines 20–28), `search_knowledge_base` (lines 72–95)
  - `evals/retrieval_eval.py`: `evaluate_retrieval` (lines 43–114), `build_bm25_retriever` (lines 149–158)
- **Confirmed Root Cause**:
  1. **Scorer & direction**: The default retriever is **BM25 only** (`BM25Retriever` via `rank_bm25.BM25Okapi`), where higher score = more relevant (`reverse=True`).
  2. **Zero-score & irrelevant chunks**: `BM25Retriever.search` (lines 63–72) slices `[:top_k]` without filtering out `score <= 0` chunks or low-relevance noise. Live probing confirmed `"Bayes theorem"` returns 2 `score=0.0` chunks at ranks 4–5, and `"How are you"` returns `Kukku's Gift.pdf` (`score=8.4573`) due to unstopped common words (`"are"`, `"you"`).
  3. **Eval mismatch**: `evals/retrieval_eval.py` collects `out_of_scope` rows (line 51) **but never evaluates them** (no false-positive rate or abstention metric). Additionally, `build_bm25_retriever` defaults to `use_tracked_only=True` (10 PDFs, 131 chunks), whereas `mcp_server.py` loads all files in `data/docs/` (262 chunks locally).
- **Hypothesis Check**: **Partially confirmed with nuance.** The eval set *does* include 6 `out_of_scope` rows in `evals/golden_dataset.jsonl`, but `evaluate_retrieval` completely ignores them, and evaluates 131 tracked chunks instead of the live 262 chunks.

### P4. Ungrounded / wrong answers
- **Location**:
  - `core/chat.py`: `DEFAULT_SYSTEM_PROMPT` (lines 9–15)
  - `core/tools.py`: `ToolManager.execute_tool_requests` (lines 188–207)
  - `data/docs/AIDS2 Question Bank for finals.pdf` (Module 1, Q8)
- **Confirmed Root Cause**:
  1. Inspected `AIDS2 Question Bank for finals.pdf` via BM25 chunk output: Q8 contains only the question text (`"Accuracy of a medical test for diabetes detection is 99%. Diabetes affects 1 in 10,000 people. Use Baye's theorem..."`) with no worked example or separate false-positive rate.
  2. `DEFAULT_SYSTEM_PROMPT` and tool responses provide no strict grounding instructions for `search_knowledge_base` results (do not forbid inventing numbers, do not instruct stating missing values, and do not instruct abstaining when no relevant chunks are returned).
  3. Having `search_knowledge_base` always attached/mentioned causes the model to emit unnecessary knowledge-base disclaimers on general questions.
- **Hypothesis Check**: **Confirmed.**

### P5. Timeout / cancellation
- **Location**:
  - `core/chat.py`: `Chat.run` (lines 48–70)
  - `core/ollama_service.py`: `OllamaService.chat` (line 132)
- **Confirmed Root Cause**:
  1. `Chat.run` appends the user message to `self.messages` (line 48) **before** the LLM call, and on `asyncio.TimeoutError` (lines 65–69) returns the timeout string without rolling back `self.messages`, leaving an orphan user turn (and any partial tool turns) in conversation history.
  2. `asyncio.wait_for(asyncio.to_thread(self.llm_service.chat, ...), timeout=...)` cannot cancel the blocking `ollama.chat(...)` HTTP call in the worker thread, so Ollama continues generating in the background and has no request ID to discard late completions.
- **Hypothesis Check**: **Confirmed.**

### P6. Argument typing
- **Location**:
  - `core/tools.py`: `ToolManager._parse_tool_call` (lines 61–85), `ToolManager.execute_tool_requests` (lines 156–209)
  - `mcp_server.py`: `search_knowledge_base` (lines 79–85)
- **Confirmed Root Cause**:
  `ToolManager._parse_tool_call` and `execute_tool_requests` pass `tool_input` directly to `client.call_tool(...)` without validating against the tool's `inputSchema`, coercing string/float `top_k` (e.g. `"3"`, `3.0`) to `int`, or clamping out-of-range values (e.g. `-1`, `999`).
- **Hypothesis Check**: **Confirmed.**

### P7. Latency
- **Location**:
  - `core/chat.py`: `Chat.run` (lines 52–103)
  - `core/ollama_service.py`: `OllamaService.chat` (lines 122–141)
- **Confirmed Root Cause**:
  Unnecessary tool calls from P1 cause 2+ sequential LLM generations per turn (on a ~3.95–4.62 tok/s hardware floor). `OllamaService.chat` only prints total `elapsed` when `DEBUG_LLM=1`, without per-stage timings (`prompt_eval`, `eval`, retrieval, tool execution, generation count).
- **Hypothesis Check**: **Confirmed.**

---

## Planned File Changes vs. Untouched Files

### Files Planned to Modify
- `core/tools.py`: Remove/disable plain-text JSON tool-call execution; add schema validation, `top_k` coercion/clamping, and clean error reporting.
- `core/chat.py`: Add deterministic intent routing (attach tools only when needed, block duplicate `read_doc_contents` for already-injected `@file`s), tighten system prompt & RAG grounding prompt, request-ID cancellation + history rollback on timeout/cancel, per-stage timing & generation count debug logging.
- `core/ollama_service.py`: Support cancellable streaming/request-ID cancellation, expose Ollama `prompt_eval_duration` / `eval_duration` / token counts for debug timing.
- `core/cli.py` / `core/cli_chat.py`: Ensure clean Ctrl+C / cancellation propagation and pass `@file` injected doc IDs so `Chat` blocks duplicate reads.
- `rag/retriever.py` & `mcp_server.py`: Filter zero-score / below-cutoff irrelevant chunks, add explicit "no relevant results" path, clamp `top_k` safely.
- `evals/retrieval_eval.py` & `evals/golden_dataset.jsonl`: Evaluate out-of-scope false-positive rate, add negative/off-topic/paraphrased/near-duplicate queries, align corpus mode option.
- `evals/smoke_eval.py` (or `evals/behavior_eval.py`): Single-command end-to-end behaviour eval.
- `tests/*`: Update `test_chat_executes_real_captured_json_in_content_tool_call` (which previously tested the P2 bug) and add comprehensive unit/regression tests for P1–P7 (fast fake-model suite + marked `live_ollama` smoke set).
- `README.md` & `docs/REPAIR_REPORT.md`: Final documentation and measured results.

### Files to Keep Untouched (Preserve Working Behaviour)
- `data/docs/*`: Never delete or modify user PDFs.
- `.venv/*`, `.env`: Never delete or commit secrets.
- `rag/loader.py`, `rag/chunker.py`: Preserve existing ingestion and chunking (no index/chunking rebuild unless needed).
- `mcp_client.py`: Preserve stdio transport and `cleanup()` cancel-scope handling unless a cancellation fix requires minimal adjustment.
- `main.py`: Preserve CLI entry point and `--retriever` flag.
- Existing working MCP tools/resources/prompts in `mcp_server.py` (`read_doc_contents`, `edit_document`, `docs://documents`, `docs://documents/{doc_id}`, `format`, `summarize`).
