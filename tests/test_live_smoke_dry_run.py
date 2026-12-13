import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_SMOKE_SCRIPT = REPO_ROOT / "scripts" / "live_smoke.py"


def test_live_smoke_dry_run_completes_all_10_turns(tmp_path: Path):
    out_md = tmp_path / "live_smoke_dry_run.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(LIVE_SMOKE_SCRIPT),
            "--dry-run",
            "--ram-guard-gb",
            "1.0",
            "--output",
            str(out_md),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert out_md.exists()
    content = out_md.read_text(encoding="utf-8")
    assert "Turns completed: `10/10`" in content
    assert "| `realtime_guard` | False | 0 |" in content
    assert "| `verbatim_doc_read` | False | 0 |" in content
    assert "| `missing_doc` | False | 0 |" in content
    assert "| warm |" in content
    assert "| PASS |" in content
    assert "FAIL" not in content
    assert "| # | Query | Route |" in proc.stdout
