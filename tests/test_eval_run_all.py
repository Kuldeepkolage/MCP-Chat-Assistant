from pathlib import Path

from evals import run_all


def test_eval_run_all_generates_report(tmp_path: Path):
    out = tmp_path / "EVAL_REPORT.md"
    run_all.main(["--output", str(out)])
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "Evaluation Report" in text
    assert "Held-out (32q)" in text
    assert "Combined (52q strict)" in text


def test_eval_run_all_preserves_complete_latency_when_smoke_is_partial(tmp_path: Path, capsys):
    out = tmp_path / "EVAL_REPORT.md"
    out.write_text(
        "# Evaluation Report\n\n"
        "## 6. Latency (Live Smoke)\n"
        "- Turns completed: `10/10`\n"
        "| 1 | Hello | `direct_no_tools` |\n\n"
        "## 7. Live Defects A-E & Fixes\n",
        encoding="utf-8",
    )
    partial_smoke = tmp_path / "partial_smoke.md"
    partial_smoke.write_text(
        "# Live Smoke Test Results\n\n"
        "- Timestamp: `2026-12-13 19:00:00`\n"
        "- Turns completed: `1/10`\n"
        "- **RAM Guard**: Aborted before turn 2\n",
        encoding="utf-8",
    )
    run_all.generate_eval_report(output_path=out, smoke_path=partial_smoke)
    text = out.read_text(encoding="utf-8")
    assert "Turns completed: `10/10`" in text
    assert "Turns completed: `1/10`" not in text

    complete_smoke = tmp_path / "complete_smoke.md"
    complete_smoke.write_text(
        "# Live Smoke Test Results\n\n"
        "- Timestamp: `2026-12-13 20:00:00`\n"
        "- Turns completed: `10/10`\n",
        encoding="utf-8",
    )
    run_all.generate_eval_report(output_path=out, smoke_path=complete_smoke)
    stdout = capsys.readouterr().out
    assert "2026-12-13 20:00:00" in stdout
    assert "2026-12-13 20:00:00" in out.read_text(encoding="utf-8")
