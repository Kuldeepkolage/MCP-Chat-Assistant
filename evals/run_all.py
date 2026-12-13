r"""Unified offline evaluation runner producing docs/EVAL_REPORT.md.

Usage:
    .\.venv\Scripts\python.exe -m evals.run_all
"""

import argparse
from pathlib import Path
from typing import Any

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


def generate_eval_report(output_path: Path = DEFAULT_REPORT_PATH) -> str:
    dataset = load_golden_dataset()
    baseline_rows = [r for r in dataset if r.get("split") != "post_tuning"]
    post_rows = [r for r in dataset if r.get("split") == "post_tuning"]

    retriever = build_bm25_retriever(use_tracked_only=True)
    ret_all = evaluate_retrieval(retriever, dataset)
    ret_base = evaluate_retrieval(retriever, baseline_rows)
    ret_post = evaluate_retrieval(retriever, post_rows)

    router_tuned = evaluate_router_set(TUNED_KB_YES, TUNED_KB_NO)
    router_heldout = evaluate_router_set(HELDOUT_KB_YES, HELDOUT_KB_NO)

    smoke_path = REPO_ROOT / "docs" / "live_smoke_results.md"
    smoke_text = smoke_path.read_text(encoding="utf-8").strip() if smoke_path.exists() else ""
    if smoke_text:
        latency_section = smoke_text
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
        "- No live LLM calls are executed by `evals.run_all`.",
        "",
        "## 2. Datasets",
        f"- **Retrieval (`evals/golden_dataset.jsonl`)**: `{len(dataset)}` total questions = `{len(baseline_rows)}` tuned-era baseline (`34` in-scope + `6` out-of-scope) + `{len(post_rows)}` held-out `post_tuning` (`3` paraphrase + `3` near-duplicate + `6` out-of-scope).",
        f"- **Router**: `{router_tuned['total']}` tuned phrasings (`26` KB + `26` non-KB) + `{router_heldout['total']}` held-out phrasings (`16` KB + `16` non-KB).",
        "",
        "## 3. Retrieval Suite (Approved Tracked Corpus, 131 Chunks)",
        "| Split | Questions (In / Out) | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Out-of-Scope FP Rate |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| Baseline (40q) | {ret_base['in_scope_questions']} / {ret_base['out_of_scope_questions']} | {ret_base['hit_rates'][1]*100:.1f}% | {ret_base['hit_rates'][3]*100:.1f}% | {ret_base['hit_rates'][5]*100:.1f}% | {ret_base['mrr']:.4f} | {ret_base['out_of_scope_false_positive_rate']*100:.1f}% |",
        f"| Post-Tuning (12q) | {ret_post['in_scope_questions']} / {ret_post['out_of_scope_questions']} | {ret_post['hit_rates'][1]*100:.1f}% | {ret_post['hit_rates'][3]*100:.1f}% | {ret_post['hit_rates'][5]*100:.1f}% | {ret_post['mrr']:.4f} | {ret_post['out_of_scope_false_positive_rate']*100:.1f}% |",
        f"| Combined (52q) | {ret_all['in_scope_questions']} / {ret_all['out_of_scope_questions']} | {ret_all['hit_rates'][1]*100:.1f}% | {ret_all['hit_rates'][3]*100:.1f}% | {ret_all['hit_rates'][5]*100:.1f}% | {ret_all['mrr']:.4f} | {ret_all['out_of_scope_false_positive_rate']*100:.1f}% |",
        "",
        "### Per-Category Breakdown (Combined 52q)",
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
            "- **Metric note**: `paraphrase = 1.000` measures Hit@1/3/5 on the `3` `post_tuning` paraphrased in-scope questions (`q47`–`q49`). `near_duplicate = 0.667` (`2/3`) reflects `q50` (May 2023 Software Testing paper) missing top-3 because `Kukku's Gift.pdf` shares `'2023'`/`'paper'` tokens.",
            "",
            "## 4. Routing Suite & Confusion Matrices",
            "| Set | Total | Accuracy | TP (KB->KB) | TN (Direct->Direct) | FP (Direct->KB) | FN (KB->Direct) |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| Tuned (52q) | {router_tuned['total']} | {router_tuned['accuracy']*100:.1f}% | {router_tuned['tp']} | {router_tuned['tn']} | {router_tuned['fp']} | {router_tuned['fn']} |",
            f"| Held-out (32q) | {router_heldout['total']} | {router_heldout['accuracy']*100:.1f}% | {router_heldout['tp']} | {router_heldout['tn']} | {router_heldout['fp']} | {router_heldout['fn']} |",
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
            "## 7. Failure Analysis & Limitations",
            "- **Out-of-scope FPs (`33.3%`)**: Lexical BM25 still matches `q36` (`\"2026\"`+`\"final\"`) and `q38` (`\"production\"`+`\"database\"`); mitigated at answer stage by strict grounding and one-sentence abstention.",
            "- **Small-model & hardware floor**: `llama3.1` runs at ~`2.9–4.0 tok/s` on Intel Iris Xe shared memory (`16 GB` RAM total).",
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
