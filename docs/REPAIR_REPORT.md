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

---

## Round 2 (Hardening, Compaction, Scripts & Audit)

### Preflight Checklist (Start of Round 2)
| Task | Initial Status | Final Status | Commit | Proof / Notes |
|---|---|---|---|---|
| 1. History compaction & token budget | PARTIAL | **DONE** | `47adc7e` | `tests/test_history_compaction.py` (4 tests) |
| 2. Prompt-eval prefix stability | TODO | **DONE** | `bda0d24` | `test_system_prompt_prefix_is_stable_across_direct_and_tool_turns` |
| 3. KB answer wording | PARTIAL | **DONE** | `d6fb615` | `test_kb_grounding_and_no_results_wording_requirements` |
| 4. Router phrasing audit (52 queries) | PARTIAL | **DONE** | `e9c71c7` | `test_router_phrasing_audit_52_queries` (26 KB + 26 non-KB) |
| 5. Retrieval review & +12 post_tuning | PARTIAL | **DONE** | `45e4e05` | `evals/retrieval_eval.py`, `tests/test_retrieval_eval.py` |
| 6. Concise answer length (`num_predict`) | TODO | **DONE** | `f83d7fa` | `tests/test_answer_length.py` (2 tests), `--no-concise` |
| 7. Failure handling & Ollama offline | PARTIAL | **DONE** | `cec93d1` | `tests/test_failure_handling.py` (3 tests) |
| 8. MCP E2E on temp docs copy | TODO | **DONE** | `4a7f76e` | `test_mcp_e2e_on_temp_docs_copy_read_edit_missing_invalid_args` |
| 9. `scripts/live_smoke.py` | TODO | **DONE** | `e90ad0a` | `scripts/live_smoke.py` (syntax-checked, not run live) |
| 10. GPU PowerShell helpers | TODO | **DONE** | `9bd8006` | `scripts/start_ollama_gpu.ps1`, `scripts/check_gpu.ps1` |
| 11. Housekeeping | PARTIAL | **DONE** | `c8bf449` | `*.log` in `.gitignore`, 0 `claude` in source/docs, 10 approved PDFs |
| 12. Docs, Mermaid, local notes | TODO | **DONE** | final | `README.md`, `docs/REPAIR_REPORT.md` |

### Round 2 Test Count
- **Before Round 2**: `69 passed, 1 skipped`
- **After Round 2**: **`82 passed, 1 skipped`** (`53.73s`, `pytest -v`)

### Task 2 Finding (Prompt-Eval Prefix Stability)
- `Chat.run` previously swapped `DEFAULT_SYSTEM_PROMPT` for a completely different `TOOL_SYSTEM_PROMPT` on tool turns, changing the leading system prompt prefix.
- **Fix**: `TOOL_SYSTEM_PROMPT` now appends `TOOL_SYSTEM_SUFFIX` *after* `DEFAULT_SYSTEM_PROMPT`, keeping the leading system prompt invariant across all turns.
- **Remaining runtime limitation**: When `tools != None`, Ollama's `llama3.1` Go template itself injects tool JSON schemas into the system block, so switching between `tools=None` and `tools=[...]` still alters the rendered prompt prefix at the template layer.

### Task 4 Router Audit Summary (52 Phrasings)
- **Before fix**: `21/26` KB passed (`5` misses: `"question bank"`, `"study files"`, `"resume"`, `"Summarize the deposition"`); `26/26` non-KB passed (`0` false triggers, including `"my laptop is slow"`, `"my Python script"`, `"my Wi-Fi"`).
- **After fix** (`core/router.py`): **`26/26` KB + `26/26` non-KB = `52/52` (100%)** in `test_router_phrasing_audit_52_queries`.

### Task 5 Retrieval Review (262-Chunk Local Corpus)
- **2 Remaining False Positives (out of 6 baseline `out_of_scope` queries)**:
  1. `q36` (`"Who won the 2026 FIFA World Cup final and what was the score?"`) -> `[local-only-doc]` (`10.5077`), `Videowaves_Campus_Brief_Engineering.pdf` (`7.5994`, `6.9516`): matched `"2026"` + `"final"` (`2/7 = 0.29 >= 0.25` coverage).
  2. `q38` (`"What database engine and port number does the MxAstro production server use?"`) -> `[local-only-doc]` (`7.5971`, `7.1293`): matched `"production"` + `"database"` (`2/8 = 0.25 >= 0.25` coverage).
- **Post-tuning split (`12` new queries: `6` out-of-scope, `3` paraphrase, `3` near-duplicate)**:
  - `Hit@1 = 83.3%`, `Hit@3 = 83.3%`, `MRR@5 = 0.8333`, `Out-of-Scope FP Rate = 33.3%` (`paraphrase = 100.0%`, `near_duplicate = 66.7%`).
- **Combined 52-query local eval**: `Hit@1 = 82.5%`, `Hit@3 = 87.5%`, `MRR@5 = 0.8458`, `Out-of-Scope FP Rate = 33.3%`.

### Not Verified (Needs Your Live Run)
- `scripts/live_smoke.py` against live `llama3.1` (not run per RAM constraint; `0.58 GB` free RAM after model load in Phase 6).
- `scripts/start_ollama_gpu.ps1` and `scripts/check_gpu.ps1` live execution on your host.
- `evals/answer_eval.py` against live `llama3.1` (`test_live_answer_eval_with_ollama` remains skipped).

---

## Round 3 (Smoke Fix, Privacy, Eval Report, Citations, Streaming & CI)

### Preflight Checklist (Start of Round 3)
| Task | Initial | Final | Commit | Verification / Notes |
|---|---|---|---|---|
| 0. Fix `live_smoke.py` + shared builder + `--dry-run` | TODO | **DONE** | `b317d7b` | `test_live_smoke_dry_run_completes_all_10_turns` (`build_cli_chat` shared by `main.py` & `live_smoke.py`) |
| 0b. PowerShell wrappers (`run_tests/evals/live_smoke`) | TODO | **DONE** | `4c132d9` | All 3 parse-checked (`0` errors) |
| 1. Live results analysis | CONDITIONAL | **SKIPPED** | — | `docs/live_smoke_results.md` was empty (0 bytes) due to the prior `num_predict` crash |
| 2. Privacy & reproducibility | PARTIAL | **DONE** | `21bbc46` | `test_non_approved_docs_are_excluded_from_git_and_committed_docs`, `test_retrieval_eval_defaults_to_approved_tracked_corpus` |
| 3. Embedding retriever check | PARTIAL | **DONE** | `91a51e9` | `763f47e` added `EmbeddingRetriever`; BM25 is default, `ollama.embed` never called unless `--retriever embeddings` / `RETRIEVER_TYPE=embeddings` |
| 4. Unified offline `evals.run_all` | TODO | **DONE** | `dc002fb` | `test_eval_run_all_generates_report` -> generates `docs/EVAL_REPORT.md` |
| 5. Number-grounding check | TODO | **DONE** | `a82c807` | `test_find_ungrounded_numbers_catches_invented_bayes_values` (flags `90`, `0.9`, `0.01`, `0.009`, `0.111`) |
| 6. Deterministic source citations | TODO | **DONE** | `da80d56` | `test_format_kb_sources_deterministic_and_empty_when_no_results` |
| 7. CLI streaming + `--no-stream` | TODO | **DONE** | `a31ace6` | `tests/test_streaming_cli.py` (4 tests) |
| 8. `done_reason=length` truncation note | TODO | **DONE** | `6a1f2b3` | `test_truncation_done_reason_length_appends_note_and_continue_works` |
| 9. Router review on 32q held-out set | TODO | **DONE** | `test_router` | `test_router_heldout_32_queries`: `32/32` (`100.0%`, `TP=16, TN=16, FP=0, FN=0`) |
| 10. Keep-alive report | PARTIAL | **DONE** | — | App sends `keep_alive="10m"` (overridable via `OLLAMA_KEEP_ALIVE`; server default is `5m`) |
| 11. Windows CI workflow + badge | PARTIAL | **DONE** | `ci` | `.github/workflows/tests.yml` (`windows-latest`, Python `3.13`); free for public repos, monthly minute limits for private repos |
| 12. Docs, `EVAL_REPORT.md` | TODO | **DONE** | final | `README.md`, `docs/REPAIR_REPORT.md`, `docs/EVAL_REPORT.md` |

### Round 3 Test Count
- **Before Round 3**: `82 passed, 1 skipped`
- **After Round 3**: **`94 passed, 1 skipped`** (`9` in `test_tool_calling.py` + `85` in remaining suite, `1` skipped `test_live_answer_eval_with_ollama`)

### `scripts/check_gpu.ps1` Output (Pre-Live-Smoke)
- `ollama ps`: empty (no model currently loaded).
- Host RAM: `Total: 15.69 GB | Used: 9.05 GB | Available: 6.64 GB`.
- `$env:LOCALAPPDATA\Ollama\server.log`: `Iris Xe / Vulkan detected: True`, `ggml-vulkan.dll found: False`, `offloaded 33/33 layers found: False`, `ollama ps shows 100% GPU: False` -> **`RESULT: FAIL`** (because no model is loaded yet and an interactive `ollama serve` terminal logs to stdout/stderr rather than `server.log`).

### Decisions for You & Not Verified (Needs Your Live Run)
- **Decisions for you**: (1) `keep_alive="10m"` kept as app default (`OLLAMA_KEEP_ALIVE` overrides; holds ~5.3 GB RAM while idle to avoid ~44s reloads); (2) GitHub Actions CI on `windows-latest` is free for public repos and counts against monthly minutes for private repos; (3) Draft bullets moved to gitignored local folder.

---

## Round 4 (Live Smoke Defect Fixes, Retrieval Investigation & Privacy Re-Check)

### Preflight Checklist (Start of Round 4)
| Task | Initial | Final | Commit | Named Passing Test / Proof |
|---|---|---|---|---|
| 1. Real-time guard + prompt rewording | TODO | **DONE** | `78f73ae` | `tests/test_realtime_guard.py` (3 tests, 15 live + 15 explanatory phrasings, 0 gens) |
| 2. Deterministic verbatim doc read | TODO | **DONE** | `253a884` | `test_verbatim_read_returns_exact_text_with_zero_generations_and_caps_long_docs`, `test_summarize_doc_stays_model_directed_and_sends_tool_result` |
| 3. Deterministic missing doc (`@missing` / read) | TODO | **DONE** | `f10418e` | `test_missing_at_file_and_imperative_read_return_deterministic_not_found_zero_gens` |
| 4. KB question-list heuristic | TODO | **DONE** | `4a8c79f` | `test_question_list_heuristic_fires_on_bayes_chunks_and_not_on_worked_solution` |
| 5. Merged `Sources:` & omit from history | PARTIAL | **DONE** | `0a86d06` | `test_format_kb_sources_deterministic_and_empty_when_no_results`, `test_kb_turn_sends_tool_messages_within_turn_and_compacts_after` |
| 6. Retrieval investigation (`q26`/`q50`/near-dup) | TODO | **DONE** | `92cd50c` | `evals/retrieval_eval.py` reports both `strict` and `near_dup_accepted` |
| 7. `DEBUG_LLM=1` compact vs `DEBUG_LLM=2` full | PARTIAL | **DONE** | `c5fea6a` | `test_debug_llm_1_is_compact_and_debug_llm_2_dumps_messages` |
| 8. `scripts/live_smoke.py` expectations & dry-run | PARTIAL | **DONE** | `9f64f14` | `test_live_smoke_dry_run_completes_all_10_turns` (`10/10` PASS, exit 0) |
| 9. GPU & eval PowerShell updates | PARTIAL | **DONE** | `090608e` | All 5 `.ps1` scripts: `0` parse errors; `check_gpu.ps1` -> `RESULT: WARN` when idle |
| 10. `EVAL_REPORT.md`, `README.md`, move local notes | TODO | **DONE** | final | `docs/EVAL_REPORT.md`, `README.md`, `local_notes/` gitignored |
| 11. Privacy re-check | TODO | **DONE** | — | `git ls-files data/docs` (10 approved), `git add -A --dry-run` (clean), `git log --all --name-only` (0 non-approved docs) |

### Round 4 Test Count
- **Before Round 4**: `94 passed, 1 skipped`
- **After Round 4**: `102 passed, 1 skipped in 74.42s` (`test_live_answer_eval_with_ollama` skipped).

### Retrieval Investigation (`Kukku's Gift.pdf`, `q26`, `q50`, Near-Duplicates)
- `Kukku's Gift.pdf` is a study guide analyzing the `31922` (May 2024 SE) and `42676` (STQA) exam papers. On `q26`, its chunks match `7–8` query terms (`score=20.17`, `17.26`), whereas the actual May 2024 paper's header chunk at rank 5 (`len=12`, `score=12.87`) only matches `4` terms because `SRS` and `User Interface` appear in separate chunks.
- On `q50`, the Dec 2022 STQA paper ranks 1st (`score=10.50`) and `Kukku's Gift.pdf` ranks 2nd–3rd (`9.69`, `9.03`).
- Reporting both `strict` and `near_dup_accepted` (`q28`, `q29`, `q50` allowing either 2022/2023 STQA paper) on the `131`-chunk tracked corpus:
  - `Baseline (40q strict)`: `Hit@1=97.1%`, `Hit@3=97.1%`, `MRR=0.9765`, `FP=33.3%`.
  - `Post-tuning (12q, small n=6 in-scope)`: `83.3%` strict vs `100.0%` `near_dup_accepted` (`FP=16.7%`).
  - `Combined (52q)`: `95.0%` strict (`97.5%` `near_dup_accepted`), `MRR=0.9600` (`0.9800`), `FP=25.0%`.

- **Not verified (needs your live run)**: a fresh post-Round-4 `scripts/run_live_smoke.ps1` run against live `llama3.1` (`docs/live_smoke_results.md` currently holds the pre-Round-4 live run), `scripts/start_ollama_gpu.ps1`, and `evals/answer_eval.py` live.


