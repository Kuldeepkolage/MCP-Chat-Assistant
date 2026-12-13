from unittest.mock import patch

from ollama._types import ChatResponse, Message

from core.chat import Chat, CONCISE_SUFFIX
from core.ollama_service import OllamaService
from main import parse_args


async def test_concise_default_passes_num_predict_and_instruction():
    captured = []

    def fake_ollama(**kwargs):
        captured.append(kwargs)
        return ChatResponse(model="llama3.1", message=Message(role="assistant", content="Short answer."))

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={})
    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        await chat.run("What is DNS?")

    assert len(captured) == 1
    assert captured[0]["options"]["num_predict"] == Chat.DEFAULT_NUM_PREDICT
    assert CONCISE_SUFFIX in captured[0]["messages"][0]["content"]


async def test_concise_disabled_via_env_or_flag_removes_num_predict(monkeypatch):
    monkeypatch.setenv("CONCISE_ANSWERS", "0")
    captured = []

    def fake_ollama(**kwargs):
        captured.append(kwargs)
        return ChatResponse(model="llama3.1", message=Message(role="assistant", content="Detailed answer."))

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={})
    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        await chat.run("What is DNS?")

    assert "options" not in captured[0] or "num_predict" not in captured[0].get("options", {})
    assert CONCISE_SUFFIX not in captured[0]["messages"][0]["content"]

    ns = parse_args(["--no-concise"])
    assert ns.no_concise is True
