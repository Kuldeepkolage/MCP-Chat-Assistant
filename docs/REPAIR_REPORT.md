# Orchestration, RAG, Timeout & Eval Repair Report

Branch: `fix/orchestration-audit` (left unmerged for review)

---

## 1. Files Changed, Untouched, and Modified Tests

### Files Created / Modified
- `docs/AUDIT_MAPPING.md` — Phase 0 root-cause mapping for P1–P7.
- `core/tools.py` — Restricted text-JSON fallback, added schema validation & `top_k` coercion/clamping (`1..5`), blocked duplicate `read_doc_contents` for injected `@file`s, added `NO_RESULTS_MESSAGE` path for empty `search_knowledge_base` results.
- `core/router.py` — Deterministic pre-model intent router (`route_query`).
- `core/chat.py` — Integrated `route_query`, separate `DEFAULT_SYSTEM_PROMPT` (no-tools) vs `TOOL_SYSTEM_PROMPT` (tools), safe history trimming (`_trim_history`), streaming + inactivity/overall timeout + request-ID cancellation + history rollback, per-stage timing & generation counts (`last_turn_metrics`).
- `core/cli_chat.py` — Tracks `_last_injected_docs` and `_last_was_command` for the router/blocker, tightened `@file` `<context>` wrapper.
- `core/ollama_service.py` — Streaming consumer (`_consume_stream`) with `cancel_event` and inactivity timeout, `keep_alive` support, per-call timing/token metrics (`last_call_metrics`).
- `core/grounding.py` — Deterministic `safe_eval_arithmetic` (AST-based) and `bayes_ppv` helper with missing-input reporting.
- `rag/retriever.py` — Stopword removal (`STOPWORDS`), zero-score filtering, relative-score cutoff (`0.35`), query-term coverage gate (`0.25`), tiny-corpus fallback (`<= 3` chunks).
- `evals/retrieval_eval.py` — Added `out_of_scope_false_positive_rate` evaluation and local `262`-chunk `main()` evaluation.
- `evals/smoke_eval.py` — Single-command live Ollama smoke suite.
- `tests/test_router.py`, `tests/test_timeout_cancellation.py`, `tests/test_rag_grounding.py`, `tests/test_regression_25.py` — New test suites.
- `README.md`, `docs/REPAIR_REPORT.md` — Updated documentation and final report.

### Files Deliberately Untouched
- `data/docs/*`, `.venv/*`, `.env`, `rag/loader.py`, `rag/chunker.py`, `mcp_client.py`, `main.py`, `mcp_server.py`.

### Renamed / Changed Existing Tests
- `tests/test_tool_calling.py`:
  - Replaced `test_chat_executes_real_captured_json_in_content_tool_call` (which enforced the old prose-embedded JSON bug) with `test_chat_rejects_prose_embedded_json_and_allows_strict_json_only`.
  - Expanded `test_json_in_content_rejects_unknown_tool_and_invalid_schema` (added `tools=[]` and prose-embedded JSON checks).
  - Added `test_tool_argument_validation_and_top_k_coercion_clamping`.
- `tests/test_mcp_server.py`:
  - Updated `test_search_knowledge_base_returns_ranked_chunks_with_sources` (`len(results) == 2` -> `1`, because `other.txt` is unrelated zero-score content).
- `tests/test_rag_retriever.py`:
  - Updated `test_bm25_search_ranks_relevant_chunk_first` (`len(results) == 2` -> `1`, because unrelated chunks have `score=0.0`).

---

## 2. Root Causes per P1–P7 & Hypothesis Check

| ID | Problem | Root Cause (File / Function) | Hypothesis Check |
|---|---|---|---|
| **P1** | Over-eager tool calling | `core/chat.py:Chat.run` unconditionally attached all MCP tools on every turn, including greetings, general questions, follow-ups, and `@file` turns. | **Confirmed.** |
| **P2** | Text JSON executed as tool call | `core/chat.py:Chat.run` + `core/tools.py:ToolManager.extract_tool_calls_from_content` parsed `{...}` JSON embedded anywhere in prose whenever `tool_calls` was empty. | **Confirmed.** |
| **P3** | Weak retrieval & eval mismatch | `rag/retriever.py:BM25Retriever.search` (BM25 only, higher = better) had no stopword removal, returned `score <= 0` chunks, and had no relative/coverage cutoff. `evals/retrieval_eval.py` collected `out_of_scope` rows but never evaluated them, and defaulted to tracked-only (131 chunks) vs live `mcp_server.py` (262 chunks). | **Partially confirmed:** `golden_dataset.jsonl` *did* have 6 `out_of_scope` rows, but `evaluate_retrieval` ignored them. |
| **P4** | Ungrounded / wrong answers | `AIDS2 Question Bank for finals.pdf` Q8 contains only the question text (no worked example, no separate FPR). `DEFAULT_SYSTEM_PROMPT` lacked grounding rules and encouraged KB disclaimers. | **Confirmed.** |
| **P5** | Timeout / cancellation | `asyncio.wait_for(asyncio.to_thread(ollama.chat, ...))` could not cancel blocking HTTP calls, and `self.messages` was appended before the call with no rollback on timeout/cancel. | **Confirmed.** |
| **P6** | Argument typing | `ToolManager._parse_tool_call` / `execute_tool_requests` passed `top_k` raw without schema validation, `str`/`float` coercion, or `[1, 5]` clamping. | **Confirmed.** |
| **P7** | Latency | P1 caused 2+ generations per turn on a ~3–4 tok/s hardware floor, and `OllamaService.chat` lacked per-stage timing breakdown. | **Confirmed.** |

*(Note: `app.egg-info/` is untracked and gitignored via `*.egg-info/`; `pip install -e .` could not regenerate offline because `setuptools` is not installed in `.venv`, and no source files contain `"claude"`.)*

---

## 3. Fixes Made, Commits, and Test Evidence

- **Phase 0 (`7449312`)**: `docs/AUDIT_MAPPING.md` — full repo inspection & baseline.
- **Phase 1 (`cb9ea8c`)**: Strict whole-message-only text-JSON fallback + schema validation + `top_k` coercion/clamping (`[1, 5]`).
  - *Evidence*: `test_chat_rejects_prose_embedded_json_and_allows_strict_json_only`, `test_json_in_content_rejects_unknown_tool_and_invalid_schema`, `test_tool_argument_validation_and_top_k_coercion_clamping`.
- **Measure-only eval (`56fe4ff`)**: `evals/retrieval_eval.py` updated to report `Out-of-Scope FP Rate` and run on all 262 local chunks.
- **Phase 2 (`34ba763`)**: `core/router.py` deterministic routing, no tools on non-KB/injected-`@file` turns, duplicate `read_doc_contents` block, tightened prompts, safe history trimming.
  - *Evidence*: `test_router_no_tools_for_greetings_general_and_followups`, `test_router_skips_tools_when_only_injected_at_file_is_referenced`, `test_chat_sends_none_tools_on_direct_turn_and_single_generation`, `test_clichat_blocks_duplicate_read_for_already_injected_at_file`, `test_chat_trim_history_preserves_user_boundary`.
- **Phase 3 (`a3eac64`)**: Streaming with `inactivity_timeout` (`60s`) + overall `request_timeout` (`180s`), `cancel_event`, `request_id`, `keep_alive="10m"`, and `self.messages` rollback.
  - *Justification*: Streaming with `.close()` on a dedicated reader thread aborts the underlying HTTP stream on timeout/Ctrl+C without breaking existing non-streaming `ChatResponse` test mocks.
  - *Evidence*: `test_timeout_rolls_back_history_and_next_turn_is_clean`, `test_streaming_inactivity_timeout_closes_stream_and_rolls_back`, `test_cancelled_turn_sets_cancel_event_and_rolls_back_history`.
- **Phase 4 (`a131a83`, `7422bf7`)**: BM25 stopword removal, zero-score dropping, `0.35` relative cutoff, `0.25` query-coverage gate, `NO_RESULTS_MESSAGE` path, `TOOL_SYSTEM_PROMPT` grounding, and `core/grounding.py` deterministic helpers.
  - *Evidence*: `test_bm25_drops_stopwords_zero_scores_and_relative_tail`, `test_bm25_preserves_diabetes_original_and_paraphrase_and_rejects_nonsense`, `test_tool_manager_adds_no_results_or_grounding_note_for_kb_search`, `test_deterministic_grounding_helpers`.
- **Phase 5 (`a19f803`)**: 25-item regression suite (`tests/test_regression_25.py`) and `evals/smoke_eval.py`.
  - *Evidence*: `test_reg_01_to_06_*` through `test_reg_16_to_25_*` (all 5 test groups covering items 1–25).
- **Phase 6 (`84a8b24`)**: Per-stage timing (`load_s`, `prompt_eval_s/tokens`, `eval_s/tokens`, `tool_exec_s`, `total_s`) and `generations` count in `OllamaService` and `Chat`.

---

## 4. Test Suite Results (Before vs. After)

| Run | Passed | Failed | Skipped | Notes |
|---|---:|---:|---:|---|
| **Baseline (Phase 0)** | 49 | 0 | 1 | `test_live_answer_eval_with_ollama` skipped (`RUN_LIVE_OLLAMA != 1`) |
| **After Phase 6** | **69** | **0** | **1** | Fast suite (`pytest -v`, 55.40s) |

---

## 5. Retrieval Evaluation (Before vs. After)

| Corpus | Metric | Before | After |
|---|---|---:|---:|
| **Tracked (131 chunks)** | Hit Rate@1 | 91.2% | **97.1%** |
| **Tracked (131 chunks)** | Hit Rate@3 | 97.1% | **97.1%** |
| **Tracked (131 chunks)** | Hit Rate@5 | 100.0% | **100.0%** |
| **Tracked (131 chunks)** | MRR@5 | 0.9471 | **0.9765** |
| **Tracked (131 chunks)** | Out-of-Scope FP Rate | 100.0% (unmeasured) | **33.3%** |
| **Local (262 chunks, live `mcp_server`)** | Hit Rate@1 | 82.4% | **82.4%** |
| **Local (262 chunks, live `mcp_server`)** | Hit Rate@3 | 88.2% | **88.2%** |
| **Local (262 chunks, live `mcp_server`)** | Out-of-Scope FP Rate | 100.0% (6/6) | **33.3% (2/6)** |

---

## 6. Performance & Generations per Turn

- **Generations per turn (verified by `test_regression_25.py` & `test_router.py`)**:
  - Direct / greeting / general / follow-up / `@file`-only turns: **2+ -> 1 generation** (`tools=None` attached).
  - MCP read / RAG KB turns: **2 generations** (tool call -> final grounded answer).
- **Live Direct Ollama Baseline (isolated, `num_predict=64`, `keep_alive="10m"`)**:
  - Prompt: `"Write a two-sentence overview of TCP."`
  - `load_s = 43.95s` (cold load), `prompt_eval = 1.67s (19 tok)`, `eval = 22.26s (64 tok, 2.88 tok/s)`, `total = 68.05s`.
- **Live App Multi-Turn Benchmark**:
  - Halted cleanly by the `< 1.0 GB` available RAM safety guard after model load (`RAM_AFTER_LOAD: 15.11 GB used / 0.58 GB avail` out of `15.69 GB` total; `0.85 GB avail` at check). Thus app direct/RAG/MCP live timings are not reported as measured numbers here.

---

## 7. GPU Placement, Persistence, RAM & CPU Fallback

- **Persistence check**: User and Machine Windows environment variables for `OLLAMA_IGPU_ENABLE` and `OLLAMA_VULKAN` are **empty** (not persistent across reboot). When started via the Windows Ollama app without shell env vars (`server.log` at `16:08:47`), `OLLAMA_VULKAN:true` was set but `OLLAMA_IGPU_ENABLE` was empty, causing `dropping integrated GPU`.
- **Verified Vulkan GPU run (with `OLLAMA_IGPU_ENABLE=1`, `OLLAMA_VULKAN=1` in process)**:
  - `ollama_serve_err.log` startup config: `OLLAMA_IGPU_ENABLE:1`, `OLLAMA_VULKAN:true`.
  - Backend: `library=Vulkan ... name=Vulkan0 description="Intel(R) Iris(R) Xe Graphics" ... type=iGPU total="7.8 GiB" available="7.2 GiB"`.
  - DLL & offload: `loaded Vulkan backend from ...\ggml-vulkan.dll`, `load_tensors: offloaded 33/33 layers to GPU` (`Vulkan0 model buffer size = 4403.49 MiB`, `KV = 512.00 MiB`, `compute = 120.01 MiB`).
  - `ollama ps`: `llama3.1:latest | 5.3 GB | 100% GPU | 4096 | llamacpp`.
  - **CPU fallback**: None occurred during the Vulkan-enabled run.
- **RAM**: `15.69 GB` total; `8.13 GB` used (`7.57 GB` avail) before load -> `15.11 GB` used (`0.58 GB` avail) after loading `llama3.1:latest`.

---

## 8. Preserved Features Confirmed Working

All items in `PRESERVE` were verified by the passing test suite (`69 passed, 1 skipped`): `read_doc_contents`, `edit_document` + read-after-edit persistence, missing-document graceful error, `@file` injection, explicit KB search, paraphrased diabetes retrieval, follow-up `"it"` context resolution, and Vulkan 100% GPU offload.

---

## 9. Remaining Limitations

- **Hardware floor**: ~`2.9–4.0 tok/s` for an 8B model (`llama3.1`) on Intel Iris Xe shared memory, plus ~`44s` cold load time.
- **Shared RAM pressure**: With `~8.1 GB` already used by the OS/IDE/background apps, loading the `5.3 GB` model leaves `< 1 GB` free RAM, risking paging during long sessions.
- **Small-model & BM25 limits**: BM25 is lexical (2 of 6 out-of-scope queries with overlapping keywords like `"2026"`/`"final"` or `"mxastro"`/`"database"` still pass retrieval and rely on the grounding prompt); `llama3.1` 8B still requires strict prompting not to extrapolate missing numbers.

---

## 10. Decisions for You

1. **Vulkan env var persistence**: Left `OLLAMA_IGPU_ENABLE=1` and `OLLAMA_VULKAN=1` non-persistent (safe default). If you want Iris Xe GPU offload without setting them in PowerShell every session, you can set them as persistent User environment variables.
2. **RAM headroom**: Consider closing heavy browser/IDE tabs before live `llama3.1` sessions, as `< 1 GB` free RAM remains after model load on 16 GB shared memory.
3. **`app.egg-info/`**: Untracked and gitignored; left untouched on disk (`.venv` has no `setuptools` installed for offline editable rebuild).
4. **Branch**: All commits remain on `fix/orchestration-audit` for your review before merging to `main`.
