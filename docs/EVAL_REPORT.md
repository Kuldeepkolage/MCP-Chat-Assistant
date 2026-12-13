# Evaluation Report (`MCP-Chat-Assistant`)

## 1. Purpose & Methodology
- Offline, deterministic evaluation of retrieval quality, pre-model intent routing, tool-call safety, MCP end-to-end execution, failure handling, and history compaction using the **approved tracked corpus** (`10` PDFs, `131` chunks, `chunk_size=600`, `overlap=100`).
- **Tool scope (verified in `mcp_server.py`)**: `read_doc_contents` and `edit_document` operate on an **in-memory `docs` dictionary** (`deposition.md`, `report.pdf`, `financials.docx`, `outlook.pdf`, `plan.md`, `spec.txt`), while `search_knowledge_base` searches the documents loaded from `data/docs`.
- No live LLM calls are executed by `evals.run_all`.

## 2. Datasets
- **Retrieval (`evals/golden_dataset.jsonl`)**: `60` total questions = `40` tuned-era baseline (`34` in-scope + `6` out-of-scope) + `20` held-out `post_tuning` (`3` paraphrase + `3` near-duplicate + `6` `numbered_item` + `8` out-of-scope).
- **Router**: `52` tuned phrasings (`26` KB + `26` non-KB) + `32` held-out phrasings (`16` KB + `16` non-KB).

## 3. Retrieval Suite (Approved Tracked Corpus, 131 Chunks)
| Split | Questions (In / Out) | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Out-of-Scope FP Rate |
|---|---|---:|---:|---:|---:|---:|
| Baseline (40q strict) | 34 / 6 | 97.1% | 97.1% | 100.0% | 0.9765 | 33.3% |
| Post-Tuning (20q strict, n=12 in-scope) | 12 / 8 | 91.7% | 91.7% | 100.0% | 0.9333 | 12.5% |
| Post-Tuning (20q near_dup_accepted) | 12 / 8 | 100.0% | 100.0% | 100.0% | 1.0000 | 12.5% |
| Combined (60q strict) | 46 / 14 | 95.7% | 95.7% | 100.0% | 0.9652 | 21.4% |
| Combined (60q near_dup_accepted) | 46 / 14 | 97.8% | 97.8% | 100.0% | 0.9826 | 21.4% |

### Per-Category Breakdown (Combined 60q)
| Type | Count | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|---:|
| comparison | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| factual | 18 | 0.944 | 0.944 | 1.000 | 0.956 |
| list | 5 | 1.000 | 1.000 | 1.000 | 1.000 |
| near_duplicate | 3 | 0.667 | 0.667 | 1.000 | 0.733 |
| numbered_item | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| numeric | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 3 | 1.000 | 1.000 | 1.000 | 1.000 |

- **Metric note**: `paraphrase = 1.000` measures Hit@1/3/5 on the `3` `post_tuning` paraphrased in-scope questions (`q47`–`q49`). `numbered_item = 1.000` (`6/6`) is a small set authored by the same agent as the fix and `added_after_tuning`. `near_duplicate = 0.667` (`2/3`) reflects `q50` (May 2023 Software Testing paper) missing top-3 because `Kukku's Gift.pdf` chunks 6 and 5 matched `['paper', 'q1e', 'software', 'testing']` and `['q1e', 'software', 'testing', 'tracking']` (not `'2023'`).

## 4. Routing Suite & Confusion Matrices
| Set | Total | Accuracy | TP (KB->KB) | TN (Direct->Direct) | FP (Direct->KB) | FN (KB->Direct) |
|---|---:|---:|---:|---:|---:|---:|
| Tuned (52q) | 52 | 100.0% | 26 | 26 | 0 | 0 |
| Held-out (32q) | 32 | 100.0% | 16 | 16 | 0 | 0 |

> **Note on router test sets**: Both the 52q tuned set and 32q held-out set were authored by the same agent that tuned the router; they serve as **regression guards**, not independent accuracy claims.

## 5. Offline Functional & Safety Suites (Verified via `pytest -v`)
- **Tool-call safety**: `tests/test_tool_calling.py` — prose-embedded JSON rejected; `top_k` coerced/clamped `[1, 5]`; invalid/null/missing args return clean errors.
- **MCP end-to-end**: `tests/test_mcp_e2e_temp_docs.py` — read, edit+read-back, missing doc, invalid args, KB search over temp copy of docs.
- **Failure handling**: `tests/test_failure_handling.py`, `tests/test_timeout_cancellation.py`, `tests/test_ctrl_c.py` — Ollama offline, MCP unavailable, mid-stream timeout/cancel rollback.
- **History & token budget**: `tests/test_history_compaction.py` — intermediate tool messages and `@file` `<context>` compacted after turn; `1400`-token cap keeps newest turn.

## 6. Latency (Live Smoke)
Smoke run timestamp: `2026-12-13 23:01:39`. Measured on `llama3.1` (`num_predict=180`, `14/14` turns in `2026-12-13 23:01:39`: cold `load=9.27s`, warm `load=0.02–0.04s`, `4.39–5.08 tok/s`, available RAM fell from `10.01 GB` to `0.95 GB` after model load, leaving ~`1 GB` RAM headroom). Note: prompts and RAM conditions differ from the earlier audit, so before/after comparisons are **directional**, not a strict like-for-like benchmark.

# Live Smoke Test Results

- Timestamp: `2026-12-13 23:01:39`
- Model: `llama3.1` (`num_predict=180`, `ram_guard_gb=0.5`)
- Turns completed: `14/14`

| # | Query | Route | Tools | Gens | Temp | Load(s) | PromptEval | Eval | tok/s | Total(s) | RAM Before->After (GB) | Check |
|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | Hello | `direct_no_tools` | False | 1 | cold | 9.27 | 1.09s/106tok | 3.55s/18tok | 5.08 | 13.94 | 10.01 -> 0.95 | PASS |
| 2 | What is DNS? | `direct_no_tools` | False | 1 | warm | 0.02 | 0.94s/137tok | 11.19s/56tok | 5.01 | 12.17 | 0.95 -> 0.94 | PASS |
| 3 | Explain it with an example | `direct_no_tools` | False | 1 | warm | 0.03 | 0.92s/208tok | 29.22s/140tok | 4.79 | 30.18 | 0.94 -> 0.95 | PASS |
| 4 | Tell me about @deposition.md | `injected_at_file_only` | False | 1 | warm | 0.02 | 1.96s/438tok | 5.51s/27tok | 4.90 | 7.53 | 0.95 -> 0.95 | PASS |
| 5 | Read deposition.md | `verbatim_doc_read` | False | 0 | warm | 0.00 | 0.00s/0tok | 0.00s/0tok | 0.00 | 0.02 | 0.95 -> 0.95 | PASS |
| 6 | Tell me about @does_not_exist.md | `missing_doc` | False | 0 | warm | 0.00 | 0.00s/0tok | 0.00s/0tok | 0.00 | 0.01 | 0.95 -> 0.95 | PASS |
| 7 | According to my knowledge base, explain Bayes' theorem | `kb_intent` | True | 2 | warm | 0.03 | 23.72s/2173tok | 47.59s/209tok | 4.39 | 74.03 | 0.95 -> 0.99 | PASS |
| 8 | What does my knowledge base say about cooking pasta? | `kb_intent` | True | 2 | warm | 0.04 | 10.17s/2073tok | 8.46s/40tok | 4.73 | 19.08 | 0.99 -> 0.97 | PASS |
| 9 | How is the weather? | `realtime_guard` | False | 0 | warm | 0.00 | 0.00s/0tok | 0.00s/0tok | 0.00 | 0.01 | 0.97 -> 0.97 | PASS |
| 10 | continue | `continue_complete_guard` | False | 0 | warm | 0.00 | 0.00s/0tok | 0.00s/0tok | 0.00 | 0.01 | 0.97 -> 0.97 | PASS |
| 11 | What does question 8 in my question bank ask? | `kb_intent` | True | 2 | warm | 0.04 | 18.69s/2378tok | 18.67s/86tok | 4.61 | 37.68 | 0.97 -> 0.95 | PASS |
| 12 | Add the line "Reviewed." to deposition.md | `doc_intent` | True | 2 | warm | 0.04 | 17.31s/2325tok | 9.71s/46tok | 4.74 | 27.38 | 0.95 -> 0.97 | PASS |
| 13 | Read deposition.md | `verbatim_doc_read` | False | 0 | warm | 0.00 | 0.00s/0tok | 0.00s/0tok | 0.00 | 0.02 | 0.97 -> 0.96 | PASS |
| 14 | add the line "Verified." to deposition.md then Read deposition.md | `doc_intent` | True | 2 | warm | 0.04 | 20.85s/2410tok | 13.49s/62tok | 4.60 | 34.74 | 0.96 -> 0.97 | FAIL |

## Answer Previews

- **Turn 1** (`Hello`): Hello. I'm here to assist you. What can I help you with today?
- **Turn 2** (`What is DNS?`): DNS stands for Domain Name System. It's a service that translates human-readable domain names into IP addresses computer
- **Turn 3** (`Explain it with an example`): When you type "www.example.com" into your browser, my computer's DNS service does the following:  1. It breaks down "www
- **Turn 4** (`Tell me about @deposition.md`): The deposition covers the testimony of Angela Smith, P.E. No further details are provided about the context or contents 
- **Turn 5** (`Read deposition.md`): This deposition covers the testimony of Angela Smith, P.E.
- **Turn 6** (`Tell me about @does_not_exist.md`): Document does_not_exist.md was not found. Available documents: deposition.md, report.pdf, financials.docx, outlook.pdf, 
- **Turn 7** (`According to my knowledge base, explain Bayes' theorem`): Bayes' theorem is used to determine the probability of an event with uncertain knowledge. It can be represented as:  P(A
- **Turn 8** (`What does my knowledge base say about cooking pasta?`): The loaded documents do not contain information on cooking pasta.
- **Turn 9** (`How is the weather?`): I run on your computer without internet access and cannot check real-time or live information (such as current weather, 
- **Turn 10** (`continue`): My last answer was complete. Tell me what you want more detail on.
- **Turn 11** (`What does question 8 in my question bank ask?`): Your question bank contains a question asking to use Bayes' theorem to calculate the probability that a person who tests
- **Turn 12** (`Add the line "Reviewed." to deposition.md`): The line "Reviewed." has been added to deposition.md.
- **Turn 13** (`Read deposition.md`): Reviewed.TReviewed.hReviewed.iReviewed.sReviewed. Reviewed.dReviewed.eReviewed.pReviewed.oReviewed.sReviewed.iReviewed.t
- **Turn 14** (`add the line "Verified." to deposition.md then Read deposition.md`): This is the revised deposition.

## `ollama ps`

```text
NAME               ID              SIZE      PROCESSOR    CONTEXT    RUNNER      UNTIL              
llama3.1:latest    46e0c10c039e    5.3 GB    100% GPU     4096       llamacpp    9 minutes from now
```

## 7. Live Defects A-E & Live Manual Sessions
- **A (Weather hallucination & 'local' misread)**: Removed `'local'` from system prompts; added deterministic `is_realtime_query` guard (`0` generations) — **verified live** in `2026-12-13 22:30:57` smoke run.
- **B (`Read deposition.md` hallucination)**: Added deterministic verbatim `match_imperative_doc_read` (`0` generations) — **verified live** in `2026-12-13 22:30:57` smoke run; strict document-grounding rule for summarize/explain (**verified by tests only**).
- **C (`@does_not_exist.md` wasted 18.8s KB search)**: Added deterministic `missing_doc` reply listing available documents (`0` generations) — **verified live** in `2026-12-13 22:30:57` smoke run.
- **D (Bayes question-bank chunks called 'examples')**: Added deterministic `chunks_look_like_question_list` heuristic appending practice-questions note (**verified by tests only**).
- **E (Repeated `Sources:` in history)**: Merged `Sources:` per file (`(chunks 0, 2, 3)`) and omitted `Sources:` from `self.messages` history (**verified by tests only**).
- **Live manual session (Round 5)**:
  - `"What does question 8 in my question bank ask?"` chose `read_doc_contents` (wrong tool) -> fixed by **tool scoping per route** (`_filter_tools_for_route` attaches only `search_knowledge_base` on KB-only intent; **verified by tests only**).
  - `"my name is kuldeep store this in your memory"` falsely claimed it stored the name -> fixed by memory-honesty system prompt + deterministic `is_memory_persistence_query` guard (`0` generations; **verified by tests only**).
  - Live smoke RAM abort (`7.06 -> 0.39 GB`) overwrote `docs/live_smoke_results.md` -> fixed by writing aborted runs to `docs/live_smoke_partial.md`, archiving to `logs/smoke/`, pre-load `< 8 GB` RAM warning, and `evals.run_all` preserving complete latency tables (**verified by tests only**).
  - `scripts/start_ollama_gpu.ps1` crashed with `NativeCommandError` on stderr -> fixed via `cmd /c "ollama serve 2>&1" | Tee-Object` (**verified with Python stderr test only; live `ollama serve` not re-run**).
  - **Passed live**: greeting, general question (Markov Decision Process from model knowledge by design), real-time question refused, `/summarize` without id, fresh session has no history, `@deposition.md`.
- **Live manual session (Round 6)**:
  - `add the line "Reviewed" to deposition.md then Read deposition.md` returned only the original text (edit dropped) -> fixed by restricting `match_imperative_doc_read` to pure single-doc reads and routing compound/edit requests to the model with `edit_document` attached (**verified by tests only**).
  - `continue` after deterministic reply invented `"...P.E. reviewed."` -> fixed by tracking `_last_reply_truncated` and adding a `0`-gen `is_bare_continue_query` guard after complete/deterministic replies (**verified by tests only**).
  - `What does question 8 in my question bank ask?` returned chunk 0 item 5 instead of chunk 2 item 8 -> fixed by line-start numbered-item extraction (`rag/retriever.py`, `mcp_server.py`) and `not_found` handling (**verified by tests only**).
  - **Not yet verified live**: CLI token streaming and mid-generation Ctrl+C (cannot be observed from pasted terminal output; **verified by tests only**).
- **Live 14-turn smoke run (`2026-12-13 23:01:39`) findings**:
  - **Verified live**: `continue` (`0` gens, Turn 10), `What does question 8 in my question bank ask?` (returned diabetes test question, Turn 11), `Hello`, `DNS`, follow-up, `@deposition.md`, `Read deposition.md` (`0` gens), `@does_not_exist.md` (`0` gens), `Bayes' theorem`, `cooking pasta` abstention, and `How is the weather?` (`0` gens).
  - **Empty-`old_str` bug (Turn 12 & 13)**: `edit_document` accepted `old_str=""`, corrupting `deposition.md` via `str.replace("", "Reviewed.")` (`"Reviewed.TReviewed.h..."`) while Turn 13 still passed its weak substring check. Fixed via `old_str` validation (`core/tools.py`, `mcp_server.py`), deterministic edit-result reporting (`core/chat.py`), `0`-gen `safe_doc_append`, and strengthened smoke checks (**verified by tests only**).
  - **Compound turn failure (Turn 14)**: `add the line "Verified." to deposition.md then Read deposition.md` reached the model (`doc_intent`) but replied `"This is the revised deposition."` without `"Verified."` (`FAIL`); deterministic edit-result reporting now prevents false edit claims (**verified by tests only**).
  - **Bayes truncation (Turn 7)**: Second generation hit the `180`-token `num_predict` cap; `eval_count >= num_predict` now triggers the truncation note in multi-iteration turns too (**verified by tests only**).

## 8. Failure Analysis & Limitations
- **Generalization gap**: `post_tuning` (`n=12` in-scope) scores `91.7%` strict vs `97.1%` baseline (`100.0%` when `near_dup_accepted` allows both 2022/2023 Software Testing papers). On `q26`, `Kukku's Gift.pdf` chunks 6, 1, 0 rank top-3 because they match `['2024', '31922', 'design', 'engineering', 'interface', 'paper', 'software', 'user']` and `['31922', 'asked', 'engineering', 'exam', 'paper', 'software', 'srs']`.
- **Out-of-scope FPs (`33.3%` baseline / `21.4%` combined)**: Lexical BM25 still matches `q36` (`"2026"`+`"final"`) and `q38` (`"production"`+`"database"`); mitigated at answer stage by strict grounding and one-sentence abstention.
- **8B model & hardware limits**: `llama3.1` 8B ignores some prompt-only instructions (handled deterministically in code where needed); runs at ~`4.39–5.08 tok/s` (`2026-12-13 23:01:39` 14-turn run) with ~`1 GB` RAM headroom on `16 GB` shared memory (available RAM fell from `10.01 GB` to `0.95 GB` after model load).
