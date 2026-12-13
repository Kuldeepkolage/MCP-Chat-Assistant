import argparse
import asyncio
import sys
import os
from dotenv import load_dotenv
from contextlib import AsyncExitStack
from mcp_client import MCPClient
from core.ollama_service import OllamaService
from core.cli_chat import CliChat, build_cli_chat
from core.cli import CliApp

load_dotenv()

# Model config
ollama_model = os.getenv("OLLAMA_MODEL", "")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MCP Chat Assistant CLI")
    parser.add_argument(
        "--retriever",
        choices=["bm25", "embeddings"],
        default=None,
        help="Retriever backend to use for search_knowledge_base (overrides RETRIEVER_TYPE).",
    )
    parser.add_argument(
        "--no-concise",
        action="store_true",
        help="Disable concise (~150-word / num_predict) answer length limit (overrides CONCISE_ANSWERS).",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable live token streaming in CLI output (overrides STREAM_OUTPUT).",
    )
    parser.add_argument(
        "server_scripts",
        nargs="*",
        help="Optional extra MCP server scripts to connect.",
    )
    return parser.parse_args(argv)


async def main():
    parsed = parse_args()
    if parsed.retriever:
        os.environ["RETRIEVER_TYPE"] = parsed.retriever
    if parsed.no_concise:
        os.environ["CONCISE_ANSWERS"] = "0"
    if parsed.no_stream:
        os.environ["STREAM_OUTPUT"] = "0"

    llm_service = OllamaService(model=ollama_model)
    server_scripts = parsed.server_scripts
    clients = {}

    command, args = (
        ("uv", ["run", "mcp_server.py"])
        if os.getenv("USE_UV", "0") == "1"
        else (sys.executable, ["mcp_server.py"])
    )
    server_env = os.environ.copy()

    async with AsyncExitStack() as stack:
        doc_client = await stack.enter_async_context(
            MCPClient(command=command, args=args, env=server_env)
        )
        clients["doc_client"] = doc_client

        for i, server_script in enumerate(server_scripts):
            client_id = f"client_{i}_{server_script}"
            client = await stack.enter_async_context(
                MCPClient(command="uv", args=["run", server_script])
            )
            clients[client_id] = client

        chat = build_cli_chat(
            doc_client=doc_client,
            clients=clients,
            llm_service=llm_service,
        )
        cli = CliApp(chat)
        await cli.initialize()
        try:
            await cli.run()
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("\nExiting chat.")


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nGoodbye!")