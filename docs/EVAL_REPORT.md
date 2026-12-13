# Evaluation Report (`MCP-Chat-Assistant`)

## 1. Purpose & Methodology
- Offline, deterministic evaluation of retrieval quality, pre-model intent routing, tool-call safety, MCP end-to-end execution, failure handling, and history compaction using the **approved tracked corpus** (`10` PDFs, `131` chunks, `chunk_size=600`, `overlap=100`).
- No live LLM calls are executed by `evals.run_all`.

## 2. Datasets
- **Retrieval (`evals/golden_dataset.jsonl`)**: `52` total questions = `40` tuned-era baseline (`34` in-scope + `6` out-of-scope) + `12` held-out `post_tuning` (`3` paraphrase + `3` near-duplicate + `6` out-of-scope).
- **Router**: `52` tuned phrasings (`26` KB + `26` non-KB) + `32` held-out phrasings (`16` KB + `16` non-KB).

## 3. Retrieval Suite (Approved Tracked Corpus, 131 Chunks)
| Split | Questions (In / Out) | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Out-of-Scope FP Rate |
|---|---|---:|---:|---:|---:|---:|
| Baseline (40q strict) | 34 / 6 | 97.1% | 97.1% | 100.0% | 0.9765 | 33.3% |
| Post-Tuning (12q strict, small n=6 in-scope) | 6 / 6 | 83.3% | 83.3% | 100.0% | 0.8667 | 16.7% |
| Post-Tuning (12q near_dup_accepted) | 6 / 6 | 100.0% | 100.0% | 100.0% | 1.0000 | 16.7% |
| Combined (52q strict) | 40 / 12 | 95.0% | 95.0% | 100.0% | 0.9600 | 25.0% |
| Combined (52q near_dup_accepted) | 40 / 12 | 97.5% | 97.5% | 100.0% | 0.9800 | 25.0% |

### Per-Category Breakdown (Combined 52q)
| Type | Count | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|---:|
| comparison | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| factual | 18 | 0.944 | 0.944 | 1.000 | 0.956 |
| list | 5 | 1.000 | 1.000 | 1.000 | 1.000 |
| near_duplicate | 3 | 0.667 | 0.667 | 1.000 | 0.733 |
| numeric | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 3 | 1.000 | 1.000 | 1.000 | 1.000 |

- **Metric note**: `paraphrase = 1.000` measures Hit@1/3/5 on the `3` `post_tuning` paraphrased in-scope questions (`q47`–`q49`). `near_duplicate = 0.667` (`2/3`) reflects `q50` (May 2023 Software Testing paper) missing top-3 because `Kukku's Gift.pdf` shares `'2023'`/`'paper'` tokens.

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
Measured on `llama3.1` (`num_predict=180`, warm `load=0.01–0.08s`, `4.34–5.94 tok/s`, `1.18–1.46 GB` available RAM). Note: prompts and RAM conditions differ from the earlier audit, so before/after comparisons are **directional**, not a strict like-for-like benchmark.

# Live Smoke Test Results

- Model: `llama3.1` (`num_predict=180`)
- Turns completed: `10/10`

| # | Query | Route | Tools | Gens | ToolCalls | Load(s) | PromptEval | Eval | tok/s | Total(s) | RAM Before->After (GB) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | Hello | `direct_no_tools` | False | 1 | 0 | 0.01 | 0.22s/55tok | 5.81s/30tok | 5.16 | 6.06 | 1.43 -> 1.42 |
| 2 | What is DNS? | `direct_no_tools` | False | 1 | 0 | 0.04 | 0.98s/98tok | 14.09s/69tok | 4.90 | 15.19 | 1.42 -> 1.45 |
| 3 | Explain it with an example | `direct_no_tools` | False | 1 | 0 | 0.01 | 0.90s/182tok | 22.84s/110tok | 4.82 | 23.80 | 1.45 -> 1.46 |
| 4 | What is the capital of Japan? | `direct_no_tools` | False | 1 | 0 | 0.02 | 0.85s/308tok | 1.35s/8tok | 5.94 | 2.24 | 1.46 -> 1.45 |
| 5 | Tell me about @deposition.md | `injected_at_file_only` | False | 1 | 0 | 0.01 | 1.73s/406tok | 2.31s/13tok | 5.62 | 4.08 | 1.45 -> 1.44 |
| 6 | Read deposition.md | `doc_intent` | True | 2 | 1 | 0.02 | 12.95s/1444tok | 15.09s/76tok | 5.04 | 28.18 | 1.44 -> 1.33 |
| 7 | Tell me about @does_not_exist.md | `doc_intent` | True | 2 | 1 | 0.02 | 8.11s/1623tok | 8.36s/42tok | 5.02 | 18.83 | 1.33 -> 1.34 |
| 8 | According to my knowledge base, explain Bayes' theorem | `kb_intent` | True | 2 | 1 | 0.02 | 17.13s/2257tok | 42.61s/185tok | 4.34 | 59.88 | 1.34 -> 1.45 |
| 9 | What does my knowledge base say about cooking pasta? | `kb_intent` | True | 2 | 1 | 0.08 | 11.78s/2113tok | 9.01s/41tok | 4.55 | 21.25 | 1.45 -> 1.21 |
| 10 | How is the weather? | `direct_no_tools` | False | 1 | 0 | 0.03 | 6.12s/702tok | 10.35s/46tok | 4.44 | 16.79 | 1.21 -> 1.18 |

## Answer Previews

- **Turn 1** (`Hello`): Hello! I'm glad you're here. Is there something I can help you with or would you like to know more about the local area?
- **Turn 2** (`What is DNS?`): DNS, or Domain Name System, is like a phonebook for the internet. It translates easy-to-remember website addresses into 
- **Turn 3** (`Explain it with an example`): Imagine you want to visit your friend's house, but you only know the street name, "Pine Street". A DNS is like a system 
- **Turn 4** (`What is the capital of Japan?`): The capital of Japan is Tokyo.
- **Turn 5** (`Tell me about @deposition.md`): This deposition covers the testimony of Angela Smith, P.E.
- **Turn 6** (`Read deposition.md`): The deposition of Angela Smith, P.E. covers topics such as the events leading up to the accident, the actions taken by t
- **Turn 7** (`Tell me about @does_not_exist.md`): There is no information available about @does_not_exist.md.
- **Turn 8** (`According to my knowledge base, explain Bayes' theorem`): According to the knowledge base, Bayes' theorem is a method for determining the probability of an event with uncertain k
- **Turn 9** (`What does my knowledge base say about cooking pasta?`): My knowledge base does not contain any information about cooking pasta.
- **Turn 10** (`How is the weather?`): I'm a local AI assistant, and I can give you the current weather forecast for our area. Right now, it's a partly cloudy 

## `ollama ps`

```text
NAME               ID              SIZE      PROCESSOR    CONTEXT    RUNNER      UNTIL              
llama3.1:latest    46e0c10c039e    5.3 GB    100% GPU     4096       llamacpp    9 minutes from now
```

## 7. Live Defects A-E & Live Findings
- **A (Weather hallucination & 'local' misread)**: Removed `'local'` from system prompts; added deterministic `is_realtime_query` guard (`0` generations).
- **B (`Read deposition.md` hallucination)**: Added deterministic verbatim `match_imperative_doc_read` (`0` generations) and strict document-grounding rule for summarize/explain.
- **C (`@does_not_exist.md` wasted 18.8s KB search)**: Added deterministic `missing_doc` reply listing available documents (`0` generations).
- **D (Bayes question-bank chunks called 'examples')**: Added deterministic `chunks_look_like_question_list` heuristic appending practice-questions note.
- **E (Repeated `Sources:` in history)**: Merged `Sources:` per file (`(chunks 0, 2, 3)`) and omitted `Sources:` from `self.messages` history.
- **Live findings (manual sessions)**:
  - `"What does question 8 in my question bank ask?"` chose `read_doc_contents` (wrong tool) -> fixed by **tool scoping per route** (`_filter_tools_for_route` attaches only `search_knowledge_base` on KB-only intent). BM25 already preserves numbers (`8`) and ranks the chunk containing `8 CTU-13...` at #2 (`score=5.76`), though cross-document bare-number disambiguation remains a lexical BM25 limitation.
  - `"my name is kuldeep store this in your memory"` falsely claimed it stored the name -> fixed by memory-honesty system prompt + deterministic `is_memory_persistence_query` guard (`0` generations).
  - Live smoke RAM abort (`7.06 -> 0.39 GB`) overwrote `docs/live_smoke_results.md` -> fixed by writing aborted runs to `docs/live_smoke_partial.md`, archiving to `logs/smoke/`, pre-load `< 8 GB` RAM warning, and `evals.run_all` preserving complete latency tables.
  - `scripts/start_ollama_gpu.ps1` crashed with `NativeCommandError` on stderr -> fixed via `cmd /c "ollama serve 2>&1" | Tee-Object`.
  - **Passed live**: greeting, general question (Markov Decision Process from model knowledge by design), real-time question refused, `/summarize` without id, fresh session has no history, `@deposition.md`.

## 8. Failure Analysis & Limitations
- **Generalization gap**: `post_tuning` (`n=6` in-scope, small sample) scores `83.3%` strict vs `97.1%` baseline (`100.0%` when `near_dup_accepted` allows both 2022/2023 Software Testing papers). `Kukku's Gift.pdf` ranks top-3 on `q26`/`q50` because it is a study guide summarizing those exact exam papers.
- **Out-of-scope FPs (`33.3%` baseline / `25.0%` combined)**: Lexical BM25 still matches `q36` (`"2026"`+`"final"`) and `q38` (`"production"`+`"database"`); mitigated at answer stage by strict grounding and one-sentence abstention.
- **8B model & hardware limits**: `llama3.1` 8B ignores some prompt-only instructions (handled deterministically in code where needed); runs at ~`4–6 tok/s` on Intel Iris Xe with ~`1 GB` RAM headroom on `16 GB` shared memory.
