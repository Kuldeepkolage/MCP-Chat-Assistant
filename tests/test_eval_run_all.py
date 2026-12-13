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
