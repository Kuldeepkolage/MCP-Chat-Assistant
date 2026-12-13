import asyncio
import os
import sys
import time
from pathlib import Path

from core.cli_chat import CliChat
from core.ollama_service import OllamaService
from mcp_client import MCPClient

SERVER_SCRIPT = str(Path(__file__).resolve().parent.parent / "mcp_server.py")


async def run_smoke_suite() -> dict[str, dict]:
    """Run a small, capped live-Ollama smoke suite and report per-turn timings."""
    model = os.getenv("OLLAMA_MODEL", "llama3.1")
    llm = OllamaService(model=model)
    prompts = [
        ("greeting", "How are you?"),
        ("general", "What is DNS?"),
        ("at_file", "Tell me about @deposition.md"),
        ("mcp_read", "Read deposition.md"),
        (
            "rag_kb",
            "According to my knowledge base, what is the diabetes test accuracy and prevalence?",
        ),
    ]

    results: dict[str, dict] = {}
    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=llm)
        for name, query in prompts:
            t0 = time.perf_counter()
            answer = await chat.run(query)
            elapsed = time.perf_counter() - t0
            metrics = getattr(chat, "last_turn_metrics", {})
            results[name] = {
                "query": query,
                "elapsed_s": round(elapsed, 2),
                "generations": metrics.get("generations", 0),
                "attach_tools": metrics.get("attach_tools"),
                "answer_preview": answer[:140].replace("\n", " "),
            }
            print(
                f"[SMOKE] {name}: elapsed={elapsed:.2f}s "
                f"gens={metrics.get('generations')} attach_tools={metrics.get('attach_tools')} "
                f"reply={results[name]['answer_preview']!r}"
            )
    return results


def main() -> None:
    asyncio.run(run_smoke_suite())


if __name__ == "__main__":
    main()
