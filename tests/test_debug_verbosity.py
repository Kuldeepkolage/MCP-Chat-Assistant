from unittest.mock import patch

from ollama._types import ChatResponse, Message

from core.chat import Chat
from core.ollama_service import OllamaService


async def test_debug_llm_1_is_compact_and_debug_llm_2_dumps_messages(monkeypatch, capsys):
    resp = ChatResponse(model="llama3.1", message=Message(role="assistant", content="Tokyo"))
    chat = Chat(llm_service=OllamaService("llama3.1"), clients={})

    monkeypatch.setenv("DEBUG_LLM", "1")
    with patch("core.ollama_service.ollama.chat", return_value=resp):
        await chat.run("What is the capital of Japan?")
    out1 = capsys.readouterr().out
    assert "[DEBUG_LLM] turn_summary" in out1
    assert "-> messages=" not in out1

    monkeypatch.setenv("DEBUG_LLM", "2")
    with patch("core.ollama_service.ollama.chat", return_value=resp):
        await chat.run("What is the capital of Japan?")
    out2 = capsys.readouterr().out
    assert "[DEBUG_LLM] turn_summary" in out2
    assert "-> messages=" in out2
