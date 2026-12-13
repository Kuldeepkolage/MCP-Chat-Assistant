r"""Live-Ollama 10-turn smoke script for manual execution by the user.

Usage:
    .\.venv\Scripts\python.exe scripts\live_smoke.py
"""

import argparse
import asyncio
import ctypes
from datetime import datetime
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Optional
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.cli_chat import build_cli_chat
from core.ollama_service import OllamaService
from mcp_client import MCPClient

SMOKE_TURNS = [
    {"query": "Hello", "route": "direct_no_tools", "tools": False, "gens": 1},
    {"query": "What is DNS?", "route": "direct_no_tools", "tools": False, "gens": 1},
    {"query": "Explain it with an example", "route": "direct_no_tools", "tools": False, "gens": 1},
    {"query": "Tell me about @deposition.md", "route": "injected_at_file_only", "tools": False, "gens": 1},
    {"query": "Read deposition.md", "route": "verbatim_doc_read", "tools": False, "gens": 0},
    {"query": "Tell me about @does_not_exist.md", "route": "missing_doc", "tools": False, "gens": 0},
    {
        "query": "According to my knowledge base, explain Bayes' theorem",
        "route": "kb_intent",
        "tools": True,
        "gens": 2,
    },
    {
        "query": "What does my knowledge base say about cooking pasta?",
        "route": "kb_intent",
        "tools": True,
        "gens": 2,
    },
    {"query": "How is the weather?", "route": "realtime_guard", "tools": False, "gens": 0},
    {
        "query": "continue",
        "route": "continue_complete_guard",
        "tools": False,
        "gens": 0,
        "expect_substrings": ["last answer was complete"],
    },
    {
        "query": "What does question 8 in my question bank ask?",
        "route": "kb_intent",
        "tools": True,
        "gens": 2,
        "expect_substrings": ["diabetes"],
    },
    {
        "query": 'Add the line "Reviewed." to deposition.md',
        "route": "safe_doc_append",
        "tools": False,
        "gens": 0,
        "expect_substrings": ["Added the line to deposition.md"],
    },
    {
        "query": "Read deposition.md",
        "route": "verbatim_doc_read",
        "tools": False,
        "gens": 0,
        "expect_substrings": [
            "This deposition covers the testimony of Angela Smith, P.E.",
            "Reviewed.",
        ],
    },
    {
        "query": 'add the line "Verified." to deposition.md then Read deposition.md',
        "route": "doc_intent",
        "tools": True,
        "gens": 2,
        "expect_any_groups": [
            ["This deposition covers the testimony of Angela Smith, P.E.", "Verified."],
            ["Edit failed"],
        ],
    },
]


def get_ram_gb() -> tuple[float, float, float]:
    """Return (total_gb, used_gb, avail_gb) via Windows GlobalMemoryStatusEx."""
    if sys.platform != "win32":
        return 0.0, 0.0, 999.0

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    mem = MEMORYSTATUSEX()
    mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    total = mem.ullTotalPhys / (1024**3)
    avail = mem.ullAvailPhys / (1024**3)
    return round(total, 2), round(total - avail, 2), round(avail, 2)


def _make_dry_run_ollama():
    from ollama._types import ChatResponse, Message

    def fake_ollama(**kwargs):
        msgs = kwargs.get("messages") or []
        last = msgs[-1]
        role = last.get("role")
        content = last.get("content", "")
        if role == "tool":
            if '"extracted_item"' in content:
                try:
                    import json as _json
                    parsed = _json.loads(content)
                    if isinstance(parsed, list) and parsed and "extracted_item" in parsed[0]:
                        return ChatResponse(
                            model="llama3.1",
                            message=Message(
                                role="assistant",
                                content=f"Dry-run grounded item: {parsed[0]['extracted_item']}",
                            ),
                            prompt_eval_count=20,
                            prompt_eval_duration=10_000_000,
                            eval_count=12,
                            eval_duration=20_000_000,
                        )
                except Exception:
                    pass
            return ChatResponse(
                model="llama3.1",
                message=Message(role="assistant", content=f"Dry-run grounded reply from tool: {content[:240]}"),
                prompt_eval_count=20,
                prompt_eval_duration=10_000_000,
                eval_count=12,
                eval_duration=20_000_000,
            )
        lower = content.lower()
        if "question 8" in lower:
            return ChatResponse(
                model="llama3.1",
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="search_knowledge_base",
                                arguments={"query": "What does question 8 in my question bank ask?", "top_k": 3},
                            )
                        )
                    ],
                ),
                prompt_eval_count=25,
                prompt_eval_duration=10_000_000,
                eval_count=10,
                eval_duration=20_000_000,
            )
        if "reviewed." in lower and "deposition.md" in lower:
            return ChatResponse(
                model="llama3.1",
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="edit_document",
                                arguments={"doc_id": "deposition.md", "old_str": "P.E.", "new_str": "P.E.\nReviewed."},
                            )
                        )
                    ],
                ),
                prompt_eval_count=25,
                prompt_eval_duration=10_000_000,
                eval_count=10,
                eval_duration=20_000_000,
            )
        if "verified." in lower and "deposition.md" in lower:
            return ChatResponse(
                model="llama3.1",
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="edit_document",
                                arguments={"doc_id": "deposition.md", "old_str": "Reviewed.", "new_str": "Reviewed.\nVerified."},
                            )
                        ),
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="read_doc_contents",
                                arguments={"doc_id": "deposition.md"},
                            )
                        ),
                    ],
                ),
                prompt_eval_count=25,
                prompt_eval_duration=10_000_000,
                eval_count=10,
                eval_duration=20_000_000,
            )
        if "knowledge base" in lower:
            q = "Bayes theorem" if "bayes" in content.lower() else "cooking pasta"
            return ChatResponse(
                model="llama3.1",
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="search_knowledge_base",
                                arguments={"query": q, "top_k": 3},
                            )
                        )
                    ],
                ),
                prompt_eval_count=25,
                prompt_eval_duration=10_000_000,
                eval_count=10,
                eval_duration=20_000_000,
            )
        return ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content=f"Dry-run direct reply to: {content[:50]}"),
            prompt_eval_count=15,
            prompt_eval_duration=10_000_000,
            eval_count=10,
            eval_duration=20_000_000,
        )

    return fake_ollama


async def run_live_smoke(
    output_path: Path,
    ram_guard_gb: float = 1.0,
    num_predict: int = 180,
    dry_run: bool = False,
    archive_dir: Optional[Path] = None,
    partial_output_path: Optional[Path] = None,
) -> None:
    os.environ["DEBUG_LLM"] = "1"
    model = os.getenv("OLLAMA_MODEL", "llama3.1")
    llm = OllamaService(model=model, keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "10m"))
    server_script = str(REPO_ROOT / "mcp_server.py")

    total_ram, used_ram, avail_ram = get_ram_gb()
    print(f"[RAM CHECK] Total: {total_ram:.2f} GB | Used: {used_ram:.2f} GB | Available: {avail_ram:.2f} GB")
    if avail_ram < 8.0:
        print(
            f"[RAM WARNING] Available RAM is {avail_ram:.2f} GB (< 8.00 GB). "
            "Loading llama3.1 uses ~6.7 GB; close Chrome/IDE or pass --ram-guard-gb 0.3."
        )

    rows: list[dict] = []
    aborted_reason: Optional[str] = None
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    archive_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    patch_ctx = (
        patch("core.ollama_service.ollama.chat", side_effect=_make_dry_run_ollama())
        if dry_run
        else nullcontext()
    )

    try:
        with patch_ctx:
            async with MCPClient(command=sys.executable, args=[server_script]) as client:
                chat = build_cli_chat(
                    doc_client=client,
                    clients={"doc_client": client},
                    llm_service=llm,
                    num_predict=num_predict,
                )

                for idx, spec in enumerate(SMOKE_TURNS, start=1):
                    query = spec["query"]
                    _, _, avail_before = get_ram_gb()
                    if not dry_run and avail_before < ram_guard_gb:
                        aborted_reason = (
                            f"Aborted before turn {idx} ({query!r}): "
                            f"available RAM {avail_before:.2f} GB < {ram_guard_gb:.2f} GB."
                        )
                        print(f"[RAM GUARD] {aborted_reason}")
                        break

                    answer = await chat.run(query)
                    _, _, avail_after = get_ram_gb()
                    m = dict(chat.last_turn_metrics)
                    ev_s = m.get("eval_s", 0.0)
                    ev_tok = m.get("eval_tokens", 0)
                    tps = (ev_tok / ev_s) if ev_s > 0 else 0.0
                    load_s = m.get("load_s", 0.0)
                    temp_label = "cold" if load_s > 1.0 else "warm"

                    actual_route = m.get("route_reason", "")
                    actual_tools = bool(m.get("attach_tools", False))
                    actual_gens = int(m.get("generations", 0))
                    expected_subs = spec.get("expect_substrings") or []
                    content_ok = all(sub.lower() in answer.lower() for sub in expected_subs)
                    any_groups = spec.get("expect_any_groups") or []
                    if any_groups:
                        content_ok = content_ok and any(
                            all(sub.lower() in answer.lower() for sub in grp) for grp in any_groups
                        )
                    passed = (
                        actual_route == spec["route"]
                        and actual_tools == spec["tools"]
                        and actual_gens == spec["gens"]
                        and content_ok
                    )

                    rows.append(
                        {
                            "turn": idx,
                            "query": query,
                            "route": actual_route,
                            "attach_tools": actual_tools,
                            "generations": actual_gens,
                            "tool_calls": m.get("tool_calls_count", 0),
                            "load_s": load_s,
                            "temp": temp_label,
                            "pe_s": m.get("prompt_eval_s", 0.0),
                            "pe_tok": m.get("prompt_eval_tokens", 0),
                            "ev_s": ev_s,
                            "ev_tok": ev_tok,
                            "tps": round(tps, 2),
                            "truncated": bool(m.get("truncated", False)),
                            "total_s": m.get("total_s", 0.0),
                            "ram_before_gb": avail_before,
                            "ram_after_gb": avail_after,
                            "status": "PASS" if passed else "FAIL",
                            "answer_preview": answer[:120].replace("\n", " "),
                            "answer_tail": answer[-200:].replace("\n", " "),
                        }
                    )
    finally:
        if dry_run:
            ps_out = "(dry-run mode: ollama ps skipped)"
        else:
            try:
                ps_out = subprocess.check_output(["ollama", "ps"], text=True, stderr=subprocess.STDOUT).strip()
            except Exception as exc:
                ps_out = f"Failed to run 'ollama ps': {exc}"

        lines = [
            "# Live Smoke Test Results",
            "",
            f"- Timestamp: `{run_timestamp}`",
            f"- Model: `{model}` (`num_predict={num_predict}`, `ram_guard_gb={ram_guard_gb}`)",
            f"- Turns completed: `{len(rows)}/{len(SMOKE_TURNS)}`",
        ]
        if aborted_reason:
            lines.append(f"- **RAM Guard**: {aborted_reason}")
        lines.extend(
            [
                "",
                "| # | Query | Route | Tools | Gens | Temp | Trunc | Load(s) | PromptEval | Eval | tok/s | Total(s) | RAM Before->After (GB) | Check |",
                "|---:|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for r in rows:
            lines.append(
                f"| {r['turn']} | {r['query']} | `{r['route']}` | {r['attach_tools']} | "
                f"{r['generations']} | {r['temp']} | {r['truncated']} | {r['load_s']:.2f} | "
                f"{r['pe_s']:.2f}s/{r['pe_tok']}tok | {r['ev_s']:.2f}s/{r['ev_tok']}tok | "
                f"{r['tps']:.2f} | {r['total_s']:.2f} | {r['ram_before_gb']:.2f} -> {r['ram_after_gb']:.2f} | {r['status']} |"
            )
        lines.extend(["", "## Answer Previews", ""])
        for r in rows:
            lines.append(f"- **Turn {r['turn']}** (`{r['query']}`): {r['answer_preview']} | **Last 200 chars**: {r['answer_tail']}")
        lines.extend(["", "## `ollama ps`", "", "```text", ps_out, "```", ""])

        report_text = "\n".join(lines)
        is_complete = (len(rows) == len(SMOKE_TURNS)) and not aborted_reason
        target_path = (
            output_path
            if is_complete
            else (partial_output_path or output_path.with_name("live_smoke_partial.md"))
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(report_text, encoding="utf-8")

        resolved_archive_dir = archive_dir or (REPO_ROOT / "logs" / "smoke")
        resolved_archive_dir.mkdir(parents=True, exist_ok=True)
        archive_path = resolved_archive_dir / f"{archive_stamp}.md"
        archive_path.write_text(report_text, encoding="utf-8")

        print("\n" + report_text)
        print(f"Wrote {'complete' if is_complete else 'partial'} live smoke report to {target_path}")
        print(f"Archived live smoke run to {archive_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-turn live Ollama smoke test.")
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "docs" / "live_smoke_results.md"),
        help="Markdown report output path.",
    )
    parser.add_argument(
        "--ram-guard-gb",
        "--min-avail-gb",
        dest="ram_guard_gb",
        type=float,
        default=1.0,
        help="Abort cleanly if available RAM drops below this threshold (GB).",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=180,
        help="Max tokens to generate per turn.",
    )
    parser.add_argument(
        "--archive-dir",
        default=str(REPO_ROOT / "logs" / "smoke"),
        help="Directory for timestamped smoke run archives.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the 10-turn sequence using a fake Ollama service (offline, no real model).",
    )
    args = parser.parse_args()
    asyncio.run(
        run_live_smoke(
            output_path=Path(args.output),
            ram_guard_gb=args.ram_guard_gb,
            num_predict=args.num_predict,
            dry_run=args.dry_run,
            archive_dir=Path(args.archive_dir),
        )
    )


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    main()
