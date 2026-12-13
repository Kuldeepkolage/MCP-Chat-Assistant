r"""Live-Ollama 10-turn smoke script for manual execution by the user.

Usage:
    .\.venv\Scripts\python.exe scripts\live_smoke.py
"""

import argparse
import asyncio
import ctypes
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.cli_chat import CliChat
from core.ollama_service import OllamaService
from mcp_client import MCPClient

SMOKE_SEQUENCE = [
    "Hello",
    "What is DNS?",
    "Explain it with an example",
    "What is the capital of Japan?",
    "Tell me about @deposition.md",
    "Read deposition.md",
    "Tell me about @does_not_exist.md",
    "According to my knowledge base, explain Bayes' theorem",
    "What does my knowledge base say about cooking pasta?",
    "How is the weather?",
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


async def run_live_smoke(
    output_path: Path,
    min_avail_gb: float = 1.0,
    num_predict: int = 180,
) -> None:
    os.environ["DEBUG_LLM"] = "1"
    model = os.getenv("OLLAMA_MODEL", "llama3.1")
    llm = OllamaService(model=model, keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "10m"))
    server_script = str(REPO_ROOT / "mcp_server.py")

    rows: list[dict] = []
    aborted_reason: str | None = None

    async with MCPClient(command=sys.executable, args=[server_script]) as client:
        chat = CliChat(
            doc_client=client,
            clients={"doc_client": client},
            llm_service=llm,
            num_predict=num_predict,
        )

        for idx, query in enumerate(SMOKE_SEQUENCE, start=1):
            _, _, avail_before = get_ram_gb()
            if avail_before < min_avail_gb:
                aborted_reason = (
                    f"Aborted before turn {idx} ({query!r}): "
                    f"available RAM {avail_before:.2f} GB < {min_avail_gb:.2f} GB."
                )
                print(f"[RAM GUARD] {aborted_reason}")
                break

            answer = await chat.run(query)
            _, _, avail_after = get_ram_gb()
            m = dict(chat.last_turn_metrics)
            ev_s = m.get("eval_s", 0.0)
            ev_tok = m.get("eval_tokens", 0)
            tps = (ev_tok / ev_s) if ev_s > 0 else 0.0

            rows.append(
                {
                    "turn": idx,
                    "query": query,
                    "route": m.get("route_reason", ""),
                    "attach_tools": m.get("attach_tools", False),
                    "generations": m.get("generations", 0),
                    "tool_calls": m.get("tool_calls_count", 0),
                    "load_s": m.get("load_s", 0.0),
                    "pe_s": m.get("prompt_eval_s", 0.0),
                    "pe_tok": m.get("prompt_eval_tokens", 0),
                    "ev_s": ev_s,
                    "ev_tok": ev_tok,
                    "tps": round(tps, 2),
                    "total_s": m.get("total_s", 0.0),
                    "ram_before_gb": avail_before,
                    "ram_after_gb": avail_after,
                    "answer_preview": answer[:120].replace("\n", " "),
                }
            )

    try:
        ps_out = subprocess.check_output(["ollama", "ps"], text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        ps_out = f"Failed to run 'ollama ps': {exc}"

    lines = [
        "# Live Smoke Test Results",
        "",
        f"- Model: `{model}` (`num_predict={num_predict}`)",
        f"- Turns completed: `{len(rows)}/{len(SMOKE_SEQUENCE)}`",
    ]
    if aborted_reason:
        lines.append(f"- **RAM Guard**: {aborted_reason}")
    lines.extend(
        [
            "",
            "| # | Query | Route | Tools | Gens | ToolCalls | Load(s) | PromptEval | Eval | tok/s | Total(s) | RAM Before->After (GB) |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in rows:
        lines.append(
            f"| {r['turn']} | {r['query']} | `{r['route']}` | {r['attach_tools']} | "
            f"{r['generations']} | {r['tool_calls']} | {r['load_s']:.2f} | "
            f"{r['pe_s']:.2f}s/{r['pe_tok']}tok | {r['ev_s']:.2f}s/{r['ev_tok']}tok | "
            f"{r['tps']:.2f} | {r['total_s']:.2f} | {r['ram_before_gb']:.2f} -> {r['ram_after_gb']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Answer Previews",
            "",
        ]
    )
    for r in rows:
        lines.append(f"- **Turn {r['turn']}** (`{r['query']}`): {r['answer_preview']}")

    lines.extend(
        [
            "",
            "## `ollama ps`",
            "",
            "```text",
            ps_out,
            "```",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote live smoke report to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-turn live Ollama smoke test.")
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "docs" / "live_smoke_results.md"),
        help="Markdown report output path.",
    )
    parser.add_argument(
        "--min-avail-gb",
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
    args = parser.parse_args()
    asyncio.run(
        run_live_smoke(
            output_path=Path(args.output),
            min_avail_gb=args.min_avail_gb,
            num_predict=args.num_predict,
        )
    )


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    main()
