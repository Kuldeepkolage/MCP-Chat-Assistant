import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from rag.chunker import chunk_documents
from rag.loader import load_documents
from rag.retriever import BM25Retriever, Retriever

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.jsonl"
DEFAULT_DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"


def load_golden_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    """Load golden dataset rows from a JSONL file."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def get_tracked_doc_filenames(docs_dir: Path = DEFAULT_DOCS_DIR) -> Optional[set[str]]:
    """Return git-tracked filenames under data/docs when available so local runs match CI."""
    repo_root = docs_dir.parent.parent
    if not (repo_root / ".git").exists():
        return None
    try:
        output = subprocess.check_output(
            ["git", "-C", str(repo_root), "ls-files", "data/docs"],
            text=True,
        )
    except Exception:
        return None
    names = {Path(line.strip()).name for line in output.splitlines() if line.strip()}
    return names or None


def evaluate_retrieval(
    retriever: Retriever,
    dataset: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 3, 5),
    use_acceptable_sources: bool = False,
) -> dict[str, Any]:
    """Compute hit_rate@k and MRR for in-scope questions in dataset."""
    max_k = max(ks)
    in_scope = [row for row in dataset if row.get("expected_source")]
    out_of_scope = [row for row in dataset if not row.get("expected_source")]

    hits = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    misses: list[dict[str, Any]] = []

    for row in in_scope:
        results = retriever.search(row["question"], top_k=max_k)
        sources = [r.source for r in results]
        expected = row["expected_source"]
        allowed = (
            set(row.get("acceptable_sources") or [expected])
            if use_acceptable_sources
            else {expected}
        )

        rank: Optional[int] = None
        for idx, src in enumerate(sources, start=1):
            if src in allowed:
                rank = idx
                break

        rr = 1.0 / rank if rank is not None else 0.0
        reciprocal_ranks.append(rr)

        for k in ks:
            if rank is not None and rank <= k:
                hits[k] += 1

        q_type = row.get("type", "unknown")
        by_type[q_type].append({"rank": rank, "rr": rr})

        if rank is None or rank > 3:
            misses.append(
                {
                    "id": row.get("id"),
                    "type": q_type,
                    "question": row["question"],
                    "expected_source": expected,
                    "top_sources": sources[:3],
                    "rank": rank,
                }
            )

    total = len(in_scope)
    hit_rates = {k: (hits[k] / total if total else 0.0) for k in ks}
    mrr = sum(reciprocal_ranks) / total if total else 0.0

    type_breakdown: dict[str, dict[str, Any]] = {}
    for q_type, items in sorted(by_type.items()):
        n = len(items)
        type_breakdown[q_type] = {
            "count": n,
            "hit_rate@1": sum(1 for x in items if x["rank"] == 1) / n,
            "hit_rate@3": sum(1 for x in items if x["rank"] is not None and x["rank"] <= 3) / n,
            "hit_rate@5": sum(1 for x in items if x["rank"] is not None and x["rank"] <= 5) / n,
            "mrr": sum(x["rr"] for x in items) / n,
        }

    out_of_scope_fp = 0
    out_of_scope_details: list[dict[str, Any]] = []
    for row in out_of_scope:
        results = retriever.search(row["question"], top_k=max_k)
        if results:
            out_of_scope_fp += 1
            out_of_scope_details.append(
                {
                    "id": row.get("id"),
                    "question": row["question"],
                    "returned_count": len(results),
                    "top_source": results[0].source,
                    "top_score": round(results[0].score, 4),
                }
            )

    n_out = len(out_of_scope)
    false_positive_rate = (out_of_scope_fp / n_out) if n_out else 0.0

    return {
        "total_questions": len(dataset),
        "in_scope_questions": total,
        "out_of_scope_questions": n_out,
        "out_of_scope_false_positives": out_of_scope_fp,
        "out_of_scope_false_positive_rate": false_positive_rate,
        "out_of_scope_details": out_of_scope_details,
        "hit_rates": hit_rates,
        "mrr": mrr,
        "by_type": type_breakdown,
        "misses_beyond_top3": misses,
    }


def format_report_table(report: dict[str, Any], label: str = "BM25") -> str:
    hr = report["hit_rates"]
    lines = [
        f"Retrieval Evaluation ({label})",
        f"Questions: {report['in_scope_questions']} in-scope + {report['out_of_scope_questions']} out-of-scope = {report['total_questions']} total",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Hit Rate@1 | {hr[1]:.4f} ({hr[1]*100:.1f}%) |",
        f"| Hit Rate@3 | {hr[3]:.4f} ({hr[3]*100:.1f}%) |",
        f"| Hit Rate@5 | {hr[5]:.4f} ({hr[5]*100:.1f}%) |",
        f"| MRR@5      | {report['mrr']:.4f} |",
        f"| Out-of-Scope FP Rate | {report['out_of_scope_false_positive_rate']:.4f} ({report['out_of_scope_false_positive_rate']*100:.1f}%) |",
        "",
        "| Type | Count | Hit@1 | Hit@3 | Hit@5 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for q_type, stats in report["by_type"].items():
        lines.append(
            f"| {q_type} | {stats['count']} | {stats['hit_rate@1']:.3f} | "
            f"{stats['hit_rate@3']:.3f} | {stats['hit_rate@5']:.3f} | {stats['mrr']:.3f} |"
        )
    if report["misses_beyond_top3"]:
        lines.append("")
        lines.append("Misses beyond top 3:")
        for m in report["misses_beyond_top3"]:
            lines.append(
                f"  - {m['id']} ({m['type']}): expected={m['expected_source']}, "
                f"rank={m['rank']}, top3={m['top_sources']}"
            )
    return "\n".join(lines)


def build_bm25_retriever(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    chunk_size: int = 600,
    overlap: int = 100,
    use_tracked_only: bool = True,
) -> BM25Retriever:
    allowed = get_tracked_doc_filenames(docs_dir) if use_tracked_only else None
    docs = load_documents(docs_dir, allowed_files=allowed)
    chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=overlap)
    return BM25Retriever(chunks)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run BM25 retrieval evaluation.")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Evaluate on all local docs in data/docs (local only, not reproducible).",
    )
    args = parser.parse_args(argv)

    dataset = load_golden_dataset()
    baseline_rows = [r for r in dataset if r.get("split") != "post_tuning"]
    post_rows = [r for r in dataset if r.get("split") == "post_tuning"]

    use_tracked_only = not args.local
    retriever = build_bm25_retriever(use_tracked_only=use_tracked_only)
    scope_label = (
        f"BM25 Approved Tracked ({len(retriever.chunks)} chunks)"
        if use_tracked_only
        else f"BM25 Local Only - Not Reproducible ({len(retriever.chunks)} chunks)"
    )

    report_all = evaluate_retrieval(retriever, dataset)
    if args.local:
        allowed = get_tracked_doc_filenames() or set()
        for m in report_all.get("misses_beyond_top3", []):
            m["top_sources"] = [s if s in allowed else "[local-only-doc]" for s in m["top_sources"]]
        for d in report_all.get("out_of_scope_details", []):
            if d["top_source"] not in allowed:
                d["top_source"] = "[local-only-doc]"

    print(format_report_table(report_all, label=f"{scope_label} [strict]"))
    rep_neardup = evaluate_retrieval(retriever, dataset, use_acceptable_sources=True)
    print()
    print(format_report_table(rep_neardup, label=f"{scope_label} [near_dup_accepted]"))
    if post_rows:
        print()
        print(format_report_table(evaluate_retrieval(retriever, baseline_rows), label=f"{scope_label} [baseline 40q strict]"))
        print()
        print(format_report_table(evaluate_retrieval(retriever, post_rows), label=f"{scope_label} [post_tuning {len(post_rows)}q strict]"))
        print()
        print(format_report_table(evaluate_retrieval(retriever, post_rows, use_acceptable_sources=True), label=f"{scope_label} [post_tuning {len(post_rows)}q near_dup_accepted]"))


if __name__ == "__main__":
    main()
