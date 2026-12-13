import asyncio
import time
from unittest.mock import AsyncMock, patch

from ollama._types import ChatResponse, Message
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from core.chat import Chat
from core.cli import CliApp
from core.cli_chat import CliChat
from core.ollama_service import OllamaService


async def test_ollama_not_running_returns_one_line_rolls_back_and_keeps_cli_alive(capsys):
    client = AsyncMock()
    client.list_tools.return_value = []
    client.list_prompts.return_value = []
    client.read_resource.return_value = ["deposition.md"]

    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))

    with patch("core.ollama_service.ollama.chat", side_effect=ConnectionError("Failed to connect to Ollama")):
        with create_pipe_input() as pipe_in:
            app = CliApp(agent=chat, input=pipe_in, output=DummyOutput())
            app.session.prompt_async = AsyncMock(
                side_effect=["Hello", KeyboardInterrupt]
            )
            await app.run()

    captured = capsys.readouterr()
    assert "Could not connect to local Ollama server" in captured.out
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out
    assert "Exiting chat." in captured.out
    assert chat.messages == []


async def test_mcp_unavailable_and_at_missing_doc_keep_app_alive():
    broken_client = AsyncMock()
    broken_client.list_tools.side_effect = ConnectionError("MCP down")
    broken_client.read_resource.side_effect = ConnectionError("MCP down")

    chat = CliChat(doc_client=broken_client, clients={"doc_client": broken_client}, llm_service=OllamaService("llama3.1"))
    with patch(
        "core.ollama_service.ollama.chat",
        return_value=ChatResponse(model="llama3.1", message=Message(role="assistant", content="Still running.")),
    ):
        ans = await chat.run("Tell me about @does_not_exist.md")
    assert ans == "Still running."


async def test_late_response_after_timeout_never_enters_history():
    def slow_ollama(**kwargs):
        latest = kwargs["messages"][-1]["content"]
        if "first" in latest:
            time.sleep(0.25)
            return ChatResponse(model="llama3.1", message=Message(role="assistant", content="LATE_STALE_ANSWER"))
        return ChatResponse(model="llama3.1", message=Message(role="assistant", content="SECOND_ANSWER"))

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={}, request_timeout=0.05)
    with patch("core.ollama_service.ollama.chat", side_effect=slow_ollama):
        t_out = await chat.run("first slow question")
        assert "timed out" in t_out.lower()
        ans2 = await chat.run("second fast question")
        assert ans2 == "SECOND_ANSWER"

    await asyncio.sleep(0.25)
    assert all("LATE_STALE_ANSWER" not in m.get("content", "") for m in chat.messages)
    assert all("first slow question" not in m.get("content", "") for m in chat.messages)
