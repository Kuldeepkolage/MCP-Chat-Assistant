import asyncio
import time
from unittest.mock import patch

import pytest
from ollama._types import ChatResponse, Message

from core.chat import Chat
from core.ollama_service import OllamaService


def make_text_response(text: str) -> ChatResponse:
    return ChatResponse(
        model="llama3.1",
        message=Message(role="assistant", content=text),
    )


async def test_timeout_rolls_back_history_and_next_turn_is_clean():
    seen_user_messages = []

    def fake_ollama_chat(**kwargs):
        msgs = [m for m in kwargs["messages"] if m.get("role") == "user"]
        seen_user_messages.append([m["content"] for m in msgs])
        latest = msgs[-1]["content"]
        if "capital of Japan" in latest:
            time.sleep(0.25)
            return make_text_response("Tokyo")
        if "What is DNS?" in latest:
            return make_text_response("DNS resolves domain names to IP addresses.")
        if "Explain it" in latest:
            return make_text_response("For example, example.com resolves to 93.184.216.34.")
        return make_text_response("OK")

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={}, request_timeout=0.05)

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama_chat):
        # Turn 1 succeeds and stays in history
        ans1 = await chat.run("What is DNS?")
        assert "DNS" in ans1

        # Turn 2 times out -> must NOT remain in history
        ans2 = await chat.run("What is the capital of Japan?")
        assert "timed out" in ans2.lower()
        assert all("Japan" not in m.get("content", "") for m in chat.messages)

        # Turn 3 (follow-up to Turn 1) sees Turn 1, NOT Turn 2
        ans3 = await chat.run("Explain it with an example")
        assert "example.com" in ans3

    # Wait briefly for slow background thread to finish; history must still exclude Japan
    await asyncio.sleep(0.25)
    assert all("Japan" not in m.get("content", "") for m in chat.messages)
    assert seen_user_messages[-1] == ["What is DNS?", "Explain it with an example"]


async def test_streaming_inactivity_timeout_closes_stream_and_rolls_back():
    closed = {"flag": False}

    class SlowStream:
        def __iter__(self):
            return self

        def __next__(self):
            time.sleep(0.25)
            return ChatResponse(model="llama3.1", message=Message(role="assistant", content="late"))

        def close(self):
            closed["flag"] = True

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={}, request_timeout=0.5)
    chat.inactivity_timeout = 0.05

    with patch("core.ollama_service.ollama.chat", return_value=SlowStream()):
        ans = await chat.run("What is TCP?")

    assert "timed out" in ans.lower()
    assert closed["flag"] is True
    assert chat.messages == []


async def test_cancelled_turn_sets_cancel_event_and_rolls_back_history():
    observed_cancel_events = []

    def fake_ollama_chat(**kwargs):
        # Capture cancel_event if passed via stream=True; simulate blocking work
        time.sleep(0.25)
        return make_text_response("late")

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={}, request_timeout=5.0)
    orig_chat = chat.llm_service.chat

    def spy_chat(*args, **kwargs):
        if "cancel_event" in kwargs and kwargs["cancel_event"] is not None:
            observed_cancel_events.append(kwargs["cancel_event"])
        return orig_chat(*args, **kwargs)

    with patch.object(chat.llm_service, "chat", side_effect=spy_chat):
        with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama_chat):
            task = asyncio.create_task(chat.run("What is TCP?"))
            await asyncio.sleep(0.03)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    assert len(observed_cancel_events) == 1
    assert observed_cancel_events[0].is_set() is True
    assert chat.messages == []
