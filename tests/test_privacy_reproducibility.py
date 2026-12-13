import subprocess
from pathlib import Path

from evals import retrieval_eval

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "data" / "docs"


def _get_tracked_and_non_approved():
    tracked = {
        Path(line.strip()).name
        for line in subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files", "data/docs"],
            text=True,
        ).splitlines()
        if line.strip()
    }
    local_files = {p.name for p in DOCS_DIR.iterdir() if p.is_file()} if DOCS_DIR.exists() else set()
    return tracked, sorted(local_files - tracked)


def test_non_approved_docs_are_excluded_from_git_and_committed_docs():
    tracked, non_approved = _get_tracked_and_non_approved()
    assert len(tracked) == 10

    # 1. git add -A --dry-run must never stage any non-approved data/docs file
    dry_run_out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "add", "-A", "--dry-run"],
        text=True,
    )
    for fname in non_approved:
        assert fname not in dry_run_out, f"Non-approved doc {fname!r} would be staged by git add -A"

    # 2. Committed docs and eval files must not mention any non-approved filename
    targets = [
        REPO_ROOT / "README.md",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        *sorted((REPO_ROOT / "evals").glob("*.py")),
        REPO_ROOT / "evals" / "golden_dataset.jsonl",
    ]
    for path in targets:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for fname in non_approved:
            assert fname not in text, f"Non-approved filename {fname!r} found in {path}"


def test_retrieval_eval_defaults_to_approved_tracked_corpus(capsys):
    retrieval_eval.main([])
    out = capsys.readouterr().out
    assert "BM25 Approved Tracked (131 chunks)" in out
