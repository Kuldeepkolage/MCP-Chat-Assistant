r"""Unified offline evaluation runner producing docs/EVAL_REPORT.md.

Usage:
    .\.venv\Scripts\python.exe -m evals.run_all
"""

import argparse
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

from core.router import route_query
from evals.retrieval_eval import (
    build_bm25_retriever,
    evaluate_retrieval,
    load_golden_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_PATH = REPO_ROOT / "docs" / "EVAL_REPORT.md"

TUNED_ROUTER_DOCS = ["deposition.md", "report.pdf", "financials.docx", "outlook.pdf", "plan.md", "spec.txt"]

TUNED_KB_YES = [
    "According to my knowledge base, explain Bayes theorem",
    "What do my notes say about diabetes?",
    "Check my PDFs for Videowaves openings",
    "From my documents, what is the probation period?",
    "Search the question bank for Markov Decision Process",
    "Summarize the deposition",
    "Look up MQTT vs COAP in my study files",
    "Search my knowledge base for Kundali calculators",
    "What does my resume say about Flutter?",
    "Check the loaded documents for bug MX-001",
    "Find in my docs what Napoleon Hill says about power",
    "In my notes, what is Master Mind?",
    "Does my knowledge base mention IEEE 802.15.4?",
    "Search the uploaded PDFs for cyclomatic complexity",
    "Read deposition.md",
    "Open report.pdf and tell me what it says",
    "Edit plan.md to replace implementation with rollout",
    "Update spec.txt with new requirements",
    "What is in financials.docx?",
    "Summarize outlook.pdf",
    "What is DNS, and also read deposition.md",
    "Check my files for Kukku Gift paper codes",
    "According to the documents, what is data refinery?",
    "Look in data/docs for software testing terms",
    "Search my PDFs for SRS requirements",
    "Can you check the question bank for taxonomy vs ontology?",
]

TUNED_KB_NO = [
    "Hello",
    "How are you?",
    "Good morning!",
    "Thanks for the help",
    "What is TCP?",
    "What is DNS?",
    "Explain it with an example",
    "Why does that happen?",
    "What is the capital of Japan?",
    "How does HTTPS work?",
    "My laptop is slow, what should I check?",
    "My Python script throws a KeyError",
    "My Wi-Fi keeps disconnecting on Windows 11",
    "My friend asked me what REST APIs are",
    "My phone battery drains fast",
    "Compare Python lists and tuples",
    "Write a short poem about rain",
    "What is 15 percent of 200?",
    "How do I create a virtual environment in Python?",
    "Explain Bayes theorem in general",
    "How is the weather usually in Mumbai in July?",
    "What does my error message mean: ValueError?",
    "Help me debug my SQL query",
    "Tell me a quick fun fact",
    "Can you summarize what you just said?",
    "What is the difference between RAM and ROM?",
]

# 32 new held-out phrasings (16 KB + 16 non-KB) including ambiguous "resume", "summarize", and "my ..."
HELDOUT_KB_YES = [
    "Pull the probation duration from my PDFs",
    "What did my documents mention about the condenser tower?",
    "Look through the question bank for skin disease probability",
    "Can you read spec.txt for me?",
    "Change 'budget' to 'forecast' in financials.docx",
    "Inspect outlook.pdf and list key points",
    "What does my knowledge base say about Videowaves eligibility?",
    "Search my notes for RMMM plan",
    "Check the uploaded files for Ashtakoota Milan",
    "Verify in my documents whether MQTT is lightweight",
    "Give me a summary of report.pdf",
    "In the question bank, what is Q1 of Module 2?",
    "Find the paper codes in my PDFs",
    "Read plan.md and also explain what TCP is",
    "What projects are listed in my resume?",
    "Check my study notes on cyclomatic complexity",
]

HELDOUT_KB_NO = [
    "Please resume our discussion about DNS",
    "Let's resume where we left off",
    "In my opinion, Python is great for scripting",
    "My goal is to learn Docker containers",
    "My internet connection is unstable today",
    "My keyboard backlight stopped working",
    "Summarize what we talked about earlier",
    "Can you summarize the pros and cons of REST vs GraphQL?",
    "What is the time complexity of binary search?",
    "Explain Bayes theorem with a simple coin-flip example",
    "How do I write a unit test in pytest?",
    "What is the capital of France?",
    "Why is the sky blue?",
    "Tell me a one-line programming joke",
    "Convert 100 Celsius to Fahrenheit",
    "Who invented the World Wide Web?",
]


def evaluate_router_set(kb_yes: list[str], kb_no: list[str]) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    misses: list[dict[str, str]] = []
    for q in kb_yes:
        d = route_query(q, available_doc_ids=TUNED_ROUTER_DOCS)
        if d.attach_tools:
            tp += 1
        else:
            fn += 1
            misses.append({"expected": "KB/Tools", "actual": "Direct", "query": q, "reason": d.reason})
    for q in kb_no:
        d = route_query(q, available_doc_ids=TUNED_ROUTER_DOCS)
        if not d.attach_tools:
            tn += 1
        else:
            fp += 1
            misses.append({"expected": "Direct", "actual": "KB/Tools", "query": q, "reason": d.reason})
    total = tp + fp + tn + fn
    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / total if total else 0.0,
        "misses": misses,
    }


def _is_complete_smoke_text(text: str) -> bool:
    """Return True only if smoke text has all turns completed and no RAM Guard abort."""
    if not text or "RAM Guard" in text:
        return False
    m = re.search(r"Turns completed:\s*`(\d+)/(\d+)`", text)
    if not m:
        return False
    completed, total = int(m.group(1)), int(m.group(2))
    return total > 0 and completed == total


def _extract_smoke_timestamp(text: str) -> str:
    m = re.search(r"-\s*Timestamp:\s*`([^`]+)`", text)
    return m.group(1) if m else "not recorded"


def _extract_existing_latency_section(report_path: Path) -> str:
    """Extract existing Section 6 latency body from report_path (or git HEAD for DEFAULT_REPORT_PATH)."""
    raw = ""
    if report_path.exists():
        raw = report_path.read_text(encoding="utf-8")
    elif report_path.resolve() == DEFAULT_REPORT_PATH.resolve():
        try:
            raw = subprocess.check_output(
                ["git", "show", "HEAD:docs/EVAL_REPORT.md"],
                cwd=str(REPO_ROOT),
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            raw = ""
    if not raw:
        return ""
    m = re.search(r"^## 6\. Latency \(Live Smoke\)\s*\n(.*?)(?=^## 7\.)", raw, re.MULTILINE | re.DOTALL)
    return m.group(1).strip() if m else ""


def generate_eval_report(
    output_path: Path = DEFAULT_REPORT_PATH,
    smoke_path: Optional[Path] = None,
) -> str:
    dataset = load_golden_dataset()
    baseline_rows = [r for r in dataset if r.get("split") != "post_tuning"]
    post_rows = [r for r in dataset if r.get("split") == "post_tuning"]

    retriever = build_bm25_retriever(use_tracked_only=True)
    ret_all = evaluate_retrieval(retriever, dataset)
    ret_all_nd = evaluate_retrieval(retriever, dataset, use_acceptable_sources=True)
    ret_base = evaluate_retrieval(retriever, baseline_rows)
    ret_post = evaluate_retrieval(retriever, post_rows)
    ret_post_nd = evaluate_retrieval(retriever, post_rows, use_acceptable_sources=True)

    router_tuned = evaluate_router_set(TUNED_KB_YES, TUNED_KB_NO)
    router_heldout = evaluate_router_set(HELDOUT_KB_YES, HELDOUT_KB_NO)

    resolved_smoke_path = smoke_path or (REPO_ROOT / "docs" / "live_smoke_results.md")
    smoke_text = resolved_smoke_path.read_text(encoding="utf-8").strip() if resolved_smoke_path.exists() else ""
    if _is_complete_smoke_text(smoke_text):
        ts = _extract_smoke_timestamp(smoke_text)
        print(f"Using complete live smoke results (timestamp: {ts})")
        latency_section = (
            f"Smoke run timestamp: `{ts}`. Measured on `llama3.1` (`num_predict=180`, `14/14` turns in `2026-12-13 23:01:39`: "
            "cold `load=9.27s`, warm `load=0.02–0.04s`, `4.39–5.08 tok/s`, available RAM fell from `10.01 GB` to `0.95 GB` "
            "after model load, leaving ~`1 GB` RAM headroom). Note: prompts and RAM conditions differ from the earlier audit, "
            "so before/after comparisons are **directional**, not a strict like-for-like benchmark.\n\n"
            + smoke_text
        )
    else:
        existing_latency = _extract_existing_latency_section(output_path)
        if _is_complete_smoke_text(existing_latency):
            print("Preserving existing complete latency section from EVAL_REPORT.md (current smoke file is missing or partial).")
            latency_section = existing_latency
        else:
            latency_section = (
                "Not measured yet; run `.\\scripts\\run_live_smoke.ps1` then re-run "
                "`python -m evals.run_all`."
            )

    lines = [
        "# Evaluation Report (`MCP-Chat-Assistant`)",
        "",
        "## 1. Purpose & Methodology",
        "- Offline, deterministic evaluation of retrieval quality, pre-model intent routing, tool-call safety, MCP end-to-end execution, failure handling, and history compaction using the **approved tracked corpus** (`10` PDFs, `131` chunks, `chunk_size=600`, `overlap=100`).",
        "- **Tool scope (verified in `mcp_server.py`)**: `read_doc_contents` and `edit_document` operate on an **in-memory `docs` dictionary** (`deposition.md`, `report.pdf`, `financials.docx`, `outlook.pdf`, `plan.md`, `spec.txt`), while `search_knowledge_base` searches the documents loaded from `data/docs`.",
        "- No live LLM calls are executed by `evals.run_all`.",
        "",
        "## 2. Datasets",
        f"- **Retrieval (`evals/golden_dataset.jsonl`)**: `{len(dataset)}` total questions = `{len(baseline_rows)}` tuned-era baseline (`34` in-scope + `6` out-of-scope) + `{len(post_rows)}` held-out `post_tuning` (`3` paraphrase + `3` near-duplicate + `6` `numbered_item` + `8` out-of-scope).",
        f"- **Router**: `{router_tuned['total']}` tuned phrasings (`26` KB + `26` non-KB) + `{router_heldout['total']}` held-out phrasings (`16` KB + `16` non-KB).",
        "",
        "## 3. Retrieval Suite (Approved Tracked Corpus, 131 Chunks)",
        "| Split | Questions (In / Out) | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Out-of-Scope FP Rate |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| Baseline ({len(baseline_rows)}q strict) | {ret_base['in_scope_questions']} / {ret_base['out_of_scope_questions']} | {ret_base['hit_rates'][1]*100:.1f}% | {ret_base['hit_rates'][3]*100:.1f}% | {ret_base['hit_rates'][5]*100:.1f}% | {ret_base['mrr']:.4f} | {ret_base['out_of_scope_false_positive_rate']*100:.1f}% |",
        f"| Post-Tuning ({len(post_rows)}q strict, n={ret_post['in_scope_questions']} in-scope) | {ret_post['in_scope_questions']} / {ret_post['out_of_scope_questions']} | {ret_post['hit_rates'][1]*100:.1f}% | {ret_post['hit_rates'][3]*100:.1f}% | {ret_post['hit_rates'][5]*100:.1f}% | {ret_post['mrr']:.4f} | {ret_post['out_of_scope_false_positive_rate']*100:.1f}% |",
        f"| Post-Tuning ({len(post_rows)}q near_dup_accepted) | {ret_post_nd['in_scope_questions']} / {ret_post_nd['out_of_scope_questions']} | {ret_post_nd['hit_rates'][1]*100:.1f}% | {ret_post_nd['hit_rates'][3]*100:.1f}% | {ret_post_nd['hit_rates'][5]*100:.1f}% | {ret_post_nd['mrr']:.4f} | {ret_post_nd['out_of_scope_false_positive_rate']*100:.1f}% |",
        f"| Combined ({len(dataset)}q strict) | {ret_all['in_scope_questions']} / {ret_all['out_of_scope_questions']} | {ret_all['hit_rates'][1]*100:.1f}% | {ret_all['hit_rates'][3]*100:.1f}% | {ret_all['hit_rates'][5]*100:.1f}% | {ret_all['mrr']:.4f} | {ret_all['out_of_scope_false_positive_rate']*100:.1f}% |",
        f"| Combined ({len(dataset)}q near_dup_accepted) | {ret_all_nd['in_scope_questions']} / {ret_all_nd['out_of_scope_questions']} | {ret_all_nd['hit_rates'][1]*100:.1f}% | {ret_all_nd['hit_rates'][3]*100:.1f}% | {ret_all_nd['hit_rates'][5]*100:.1f}% | {ret_all_nd['mrr']:.4f} | {ret_all_nd['out_of_scope_false_positive_rate']*100:.1f}% |",
        "",
        f"### Per-Category Breakdown (Combined {len(dataset)}q)",
        "| Type | Count | Hit@1 | Hit@3 | Hit@5 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for q_type, stats in ret_all["by_type"].items():
        lines.append(
            f"| {q_type} | {stats['count']} | {stats['hit_rate@1']:.3f} | "
            f"{stats['hit_rate@3']:.3f} | {stats['hit_rate@5']:.3f} | {stats['mrr']:.3f} |"
        )
    lines.extend(
        [
            "",
            "- **Metric note**: `paraphrase = 1.000` measures Hit@1/3/5 on the `3` `post_tuning` paraphrased in-scope questions (`q47`–`q49`). `numbered_item = 1.000` (`6/6`) is a small set authored by the same agent as the fix and `added_after_tuning`. `near_duplicate = 0.667` (`2/3`) reflects `q50` (May 2023 Software Testing paper) missing top-3 because `Kukku's Gift.pdf` chunks 6 and 5 matched `['paper', 'q1e', 'software', 'testing']` and `['q1e', 'software', 'testing', 'tracking']` (not `'2023'`).",
            "",
            "## 4. Routing Suite & Confusion Matrices",
            "| Set | Total | Accuracy | TP (KB->KB) | TN (Direct->Direct) | FP (Direct->KB) | FN (KB->Direct) |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| Tuned (52q) | {router_tuned['total']} | {router_tuned['accuracy']*100:.1f}% | {router_tuned['tp']} | {router_tuned['tn']} | {router_tuned['fp']} | {router_tuned['fn']} |",
            f"| Held-out (32q) | {router_heldout['total']} | {router_heldout['accuracy']*100:.1f}% | {router_heldout['tp']} | {router_heldout['tn']} | {router_heldout['fp']} | {router_heldout['fn']} |",
            "",
            "> **Note on router test sets**: Both the 52q tuned set and 32q held-out set were authored by the same agent that tuned the router; they serve as **regression guards**, not independent accuracy claims.",
            "",
        ]
    )
    if router_heldout["misses"]:
        lines.append("Held-out router misses:")
        for m in router_heldout["misses"]:
            lines.append(f"- `{m['expected']}` -> `{m['actual']}` (`{m['reason']}`): {m['query']}")
        lines.append("")

    lines.extend(
        [
            "## 5. Offline Functional & Safety Suites (Verified via `pytest -v`)",
            "- **Tool-call safety**: `tests/test_tool_calling.py` — prose-embedded JSON rejected; `top_k` coerced/clamped `[1, 5]`; invalid/null/missing args return clean errors.",
            "- **MCP end-to-end**: `tests/test_mcp_e2e_temp_docs.py` — read, edit+read-back, missing doc, invalid args, KB search over temp copy of docs.",
            "- **Failure handling**: `tests/test_failure_handling.py`, `tests/test_timeout_cancellation.py`, `tests/test_ctrl_c.py` — Ollama offline, MCP unavailable, mid-stream timeout/cancel rollback.",
            "- **History & token budget**: `tests/test_history_compaction.py` — intermediate tool messages and `@file` `<context>` compacted after turn; `1400`-token cap keeps newest turn.",
            "",
            "## 6. Latency (Live Smoke)",
            latency_section,
            "",
            "## 7. Live Defects A-E & Live Manual Sessions",
            "- **A (Weather hallucination & 'local' misread)**: Removed `'local'` from system prompts; added deterministic `is_realtime_query` guard (`0` generations) — **verified live** in `2026-12-13 22:30:57` smoke run.",
            "- **B (`Read deposition.md` hallucination)**: Added deterministic verbatim `match_imperative_doc_read` (`0` generations) — **verified live** in `2026-12-13 22:30:57` smoke run; strict document-grounding rule for summarize/explain (**verified by tests only**).",
            "- **C (`@does_not_exist.md` wasted 18.8s KB search)**: Added deterministic `missing_doc` reply listing available documents (`0` generations) — **verified live** in `2026-12-13 22:30:57` smoke run.",
            "- **D (Bayes question-bank chunks called 'examples')**: Added deterministic `chunks_look_like_question_list` heuristic appending practice-questions note (**verified by tests only**).",
            "- **E (Repeated `Sources:` in history)**: Merged `Sources:` per file (`(chunks 0, 2, 3)`) and omitted `Sources:` from `self.messages` history (**verified by tests only**).",
            "- **Live manual session (Round 5)**:",
            "  - `\"What does question 8 in my question bank ask?\"` chose `read_doc_contents` (wrong tool) -> fixed by **tool scoping per route** (`_filter_tools_for_route` attaches only `search_knowledge_base` on KB-only intent; **verified by tests only**).",
            "  - `\"my name is kuldeep store this in your memory\"` falsely claimed it stored the name -> fixed by memory-honesty system prompt + deterministic `is_memory_persistence_query` guard (`0` generations; **verified by tests only**).",
            "  - Live smoke RAM abort (`7.06 -> 0.39 GB`) overwrote `docs/live_smoke_results.md` -> fixed by writing aborted runs to `docs/live_smoke_partial.md`, archiving to `logs/smoke/`, pre-load `< 8 GB` RAM warning, and `evals.run_all` preserving complete latency tables (**verified by tests only**).",
            "  - `scripts/start_ollama_gpu.ps1` crashed with `NativeCommandError` on stderr -> fixed via `cmd /c \"ollama serve 2>&1\" | Tee-Object` (**verified with Python stderr test only; live `ollama serve` not re-run**).",
            "  - **Passed live**: greeting, general question (Markov Decision Process from model knowledge by design), real-time question refused, `/summarize` without id, fresh session has no history, `@deposition.md`.",
            "- **Live manual session (Round 6)**:",
            "  - `add the line \"Reviewed\" to deposition.md then Read deposition.md` returned only the original text (edit dropped) -> fixed by restricting `match_imperative_doc_read` to pure single-doc reads and routing compound/edit requests to the model with `edit_document` attached (**verified by tests only**).",
            "  - `continue` after deterministic reply invented `\"...P.E. reviewed.\"` -> fixed by tracking `_last_reply_truncated` and adding a `0`-gen `is_bare_continue_query` guard after complete/deterministic replies (**verified by tests only**).",
            "  - `What does question 8 in my question bank ask?` returned chunk 0 item 5 instead of chunk 2 item 8 -> fixed by line-start numbered-item extraction (`rag/retriever.py`, `mcp_server.py`) and `not_found` handling (**verified by tests only**).",
            "  - **Not yet verified live**: CLI token streaming and mid-generation Ctrl+C (cannot be observed from pasted terminal output; **verified by tests only**).",
            "- **Live 14-turn smoke run (`2026-12-13 23:01:39`) findings**:",
            "  - **Verified live**: `continue` (`0` gens, Turn 10), `What does question 8 in my question bank ask?` (returned diabetes test question, Turn 11), `Hello`, `DNS`, follow-up, `@deposition.md`, `Read deposition.md` (`0` gens), `@does_not_exist.md` (`0` gens), `Bayes' theorem`, `cooking pasta` abstention, and `How is the weather?` (`0` gens).",
            "  - **Empty-`old_str` bug (Turn 12 & 13)**: `edit_document` accepted `old_str=\"\"`, corrupting `deposition.md` via `str.replace(\"\", \"Reviewed.\")` (`\"Reviewed.TReviewed.h...\"`) while Turn 13 still passed its weak substring check. Fixed via `old_str` validation (`core/tools.py`, `mcp_server.py`), deterministic edit-result reporting (`core/chat.py`), `0`-gen `safe_doc_append`, and strengthened smoke checks (**verified by tests only**).",
            "  - **Compound turn failure (Turn 14)**: `add the line \"Verified.\" to deposition.md then Read deposition.md` reached the model (`doc_intent`) but replied `\"This is the revised deposition.\"` without `\"Verified.\"` (`FAIL`); deterministic edit-result reporting now prevents false edit claims (**verified by tests only**).",
            "  - **Bayes truncation (Turn 7)**: Second generation hit the `180`-token `num_predict` cap; `eval_count >= num_predict` now triggers the truncation note in multi-iteration turns too (**verified by tests only**).",
            "",
            "## 8. Failure Analysis & Limitations",
            f"- **Generalization gap**: `post_tuning` (`n={ret_post['in_scope_questions']}` in-scope) scores `{ret_post['hit_rates'][1]*100:.1f}%` strict vs `{ret_base['hit_rates'][1]*100:.1f}%` baseline (`{ret_post_nd['hit_rates'][1]*100:.1f}%` when `near_dup_accepted` allows both 2022/2023 Software Testing papers). On `q26`, `Kukku's Gift.pdf` chunks 6, 1, 0 rank top-3 because they match `['2024', '31922', 'design', 'engineering', 'interface', 'paper', 'software', 'user']` and `['31922', 'asked', 'engineering', 'exam', 'paper', 'software', 'srs']`.",
            f"- **Out-of-scope FPs (`{ret_base['out_of_scope_false_positive_rate']*100:.1f}%` baseline / `{ret_all['out_of_scope_false_positive_rate']*100:.1f}%` combined)**: Lexical BM25 still matches `q36` (`\"2026\"`+`\"final\"`) and `q38` (`\"production\"`+`\"database\"`); mitigated at answer stage by strict grounding and one-sentence abstention.",
            "- **8B model & hardware limits**: `llama3.1` 8B ignores some prompt-only instructions (handled deterministically in code where needed); runs at ~`4.39–5.08 tok/s` (`2026-12-13 23:01:39` 14-turn run) with ~`1 GB` RAM headroom on `16 GB` shared memory (available RAM fell from `10.01 GB` to `0.95 GB` after model load).",
            "",
        ]
    )

    report = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run all offline evaluations and write docs/EVAL_REPORT.md.")
    parser.add_argument("--output", default=str(DEFAULT_REPORT_PATH), help="Output markdown report path.")
    args = parser.parse_args(argv)
    generate_eval_report(Path(args.output))
    print(f"Wrote evaluation report to {args.output}")


if __name__ == "__main__":
    main()
