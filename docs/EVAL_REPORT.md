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
| Baseline (40q) | 34 / 6 | 97.1% | 97.1% | 100.0% | 0.9765 | 33.3% |
| Post-Tuning (12q) | 6 / 6 | 83.3% | 83.3% | 100.0% | 0.8667 | 16.7% |
| Combined (52q) | 40 / 12 | 95.0% | 95.0% | 100.0% | 0.9600 | 25.0% |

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

## 5. Offline Functional & Safety Suites (Verified via `pytest -v`)
- **Tool-call safety**: `tests/test_tool_calling.py` — prose-embedded JSON rejected; `top_k` coerced/clamped `[1, 5]`; invalid/null/missing args return clean errors.
- **MCP end-to-end**: `tests/test_mcp_e2e_temp_docs.py` — read, edit+read-back, missing doc, invalid args, KB search over temp copy of docs.
- **Failure handling**: `tests/test_failure_handling.py`, `tests/test_timeout_cancellation.py`, `tests/test_ctrl_c.py` — Ollama offline, MCP unavailable, mid-stream timeout/cancel rollback.
- **History & token budget**: `tests/test_history_compaction.py` — intermediate tool messages and `@file` `<context>` compacted after turn; `1400`-token cap keeps newest turn.

## 6. Latency (Live Smoke)
Not measured yet; run `.\scripts\run_live_smoke.ps1` then re-run `python -m evals.run_all`.

## 7. Failure Analysis & Limitations
- **Out-of-scope FPs (`33.3%`)**: Lexical BM25 still matches `q36` (`"2026"`+`"final"`) and `q38` (`"production"`+`"database"`); mitigated at answer stage by strict grounding and one-sentence abstention.
- **Small-model & hardware floor**: `llama3.1` runs at ~`2.9–4.0 tok/s` on Intel Iris Xe shared memory (`16 GB` RAM total).
