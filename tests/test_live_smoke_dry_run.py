import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.live_smoke import _make_dry_run_ollama, run_live_smoke

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_SMOKE_SCRIPT = REPO_ROOT / "scripts" / "live_smoke.py"


def test_live_smoke_dry_run_completes_all_10_turns(tmp_path: Path):
    out_md = tmp_path / "live_smoke_dry_run.md"
    archive_dir = tmp_path / "smoke_archive"
    proc = subprocess.run(
        [
            sys.executable,
            str(LIVE_SMOKE_SCRIPT),
            "--dry-run",
            "--ram-guard-gb",
            "1.0",
            "--output",
            str(out_md),
            "--archive-dir",
            str(archive_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "[RAM CHECK]" in proc.stdout
    assert out_md.exists()
    assert not (tmp_path / "live_smoke_partial.md").exists()
    archived = list(archive_dir.glob("*.md"))
    assert len(archived) == 1

    content = out_md.read_text(encoding="utf-8")
    assert "- Timestamp: `" in content
    assert "Turns completed: `14/14`" in content
    assert "| `realtime_guard` | False | 0 |" in content
    assert "| `continue_complete_guard` | False | 0 |" in content
    assert "| `verbatim_doc_read` | False | 0 |" in content
    assert "| `missing_doc` | False | 0 |" in content
    assert "last answer was complete" in content
    assert "diabetes" in content.lower()
    assert "Reviewed." in content
    assert "Verified." in content
    assert "**Last 200 chars**:" in content
    assert "| Trunc |" in content
    assert "| warm |" in content
    assert "| PASS |" in content
    assert "FAIL" not in content
    assert "| # | Query | Route |" in proc.stdout


@pytest.mark.asyncio
async def test_smoke_checks_catch_empty_old_str_and_corrupt_readback(tmp_path: Path):
    from ollama._types import ChatResponse, Message

    out_md = tmp_path / "empty_old_str.md"
    archive_dir = tmp_path / "smoke_archive"

    # Fake model sends empty old_str on Turn 14 (and claims success), while Turn 13 is untouched.
    # Edit safety + Honest edit results must turn Turn 14 into "Edit failed: ...", which Turn 14's
    # smoke expectation explicitly allows without corrupting deposition.md!
    base_fake = _make_dry_run_ollama()

    def empty_old_str_fake(**kwargs):
        msgs = kwargs.get("messages") or []
        last = msgs[-1]
        if last.get("role") == "user" and "verified." in last.get("content", "").lower():
            return ChatResponse(
                model="llama3.1",
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="edit_document",
                                arguments={"doc_id": "deposition.md", "old_str": "", "new_str": "Verified."},
                            )
                        )
                    ],
                ),
            )
        if last.get("role") == "tool" and "old_str is empty" in last.get("content", ""):
            return ChatResponse(
                model="llama3.1",
                message=Message(role="assistant", content="Added Verified."),
            )
        return base_fake(**kwargs)

    with (
        patch("scripts.live_smoke.get_ram_gb", return_value=(15.69, 6.0, 9.69)),
        patch("core.ollama_service.ollama.chat", side_effect=empty_old_str_fake),
    ):
        await run_live_smoke(
            output_path=out_md,
            ram_guard_gb=1.0,
            num_predict=180,
            dry_run=False,
            archive_dir=archive_dir,
        )

    text = out_md.read_text(encoding="utf-8")
    assert "Edit failed:" in text
    assert "Verified.TVerified." not in text
    assert "FAIL" not in text

    # Also verify that if a corrupt document string ever reached Turn 13, Turn 13 marks FAIL
    corrupt_md = tmp_path / "corrupt.md"
    with (
        patch("scripts.live_smoke.get_ram_gb", return_value=(15.69, 6.0, 9.69)),
        patch("core.ollama_service.ollama.chat", side_effect=_make_dry_run_ollama()),
        patch(
            "core.chat.Chat.run",
            side_effect=[
                "Hi", "DNS", "Ex", "Dep", "Read", "Miss", "Bayes", "Pasta", "Weather", "Complete", "diabetes",
                "Added the line to deposition.md.",
                "Reviewed.TReviewed.hReviewed.iReviewed.s",
                "This deposition covers the testimony of Angela Smith, P.E. Verified.",
            ],
        ),
    ):
        await run_live_smoke(
            output_path=corrupt_md,
            ram_guard_gb=1.0,
            num_predict=180,
            dry_run=False,
            archive_dir=archive_dir,
        )
    assert "| 13 | Read deposition.md |" in corrupt_md.read_text(encoding="utf-8")
    assert "| FAIL |" in corrupt_md.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_live_smoke_abort_writes_partial_and_preserves_complete_file(tmp_path: Path, capsys):
    complete_md = tmp_path / "live_smoke_results.md"
    complete_md.write_text("# Previous Complete Run\n- Turns completed: `10/10`\n", encoding="utf-8")
    partial_md = tmp_path / "live_smoke_partial.md"
    archive_dir = tmp_path / "smoke_archive"

    # Initial check (7.06 GB -> triggers < 8 GB warning), turn 1 before (7.06), turn 1 after (0.39), turn 2 before (0.39 -> abort)
    ram_seq = iter([
        (15.69, 8.63, 7.06),
        (15.69, 8.63, 7.06),
        (15.69, 15.30, 0.39),
        (15.69, 15.30, 0.39),
    ])

    with (
        patch("scripts.live_smoke.get_ram_gb", side_effect=lambda: next(ram_seq, (15.69, 15.30, 0.39))),
        patch("core.ollama_service.ollama.chat", side_effect=_make_dry_run_ollama()),
        patch("scripts.live_smoke.subprocess.check_output", return_value="NAME SIZE PROCESSOR\nllama3.1 5.3 GB 100% GPU"),
    ):
        await run_live_smoke(
            output_path=complete_md,
            ram_guard_gb=1.0,
            num_predict=180,
            dry_run=False,
            archive_dir=archive_dir,
            partial_output_path=partial_md,
        )

    out = capsys.readouterr().out
    assert "[RAM WARNING]" in out
    assert "Turns completed: `10/10`" in complete_md.read_text(encoding="utf-8")
    assert partial_md.exists()
    partial_text = partial_md.read_text(encoding="utf-8")
    assert "Turns completed: `1/14`" in partial_text
    assert "**RAM Guard**: Aborted before turn 2" in partial_text
    assert len(list(archive_dir.glob("*.md"))) == 1
