from unittest.mock import patch

import pytest

from core.chat import Chat, DEFAULT_SYSTEM_PROMPT, TOOL_SYSTEM_PROMPT
from core.ollama_service import OllamaService
from core.router import MEMORY_HONESTY_MESSAGE, is_memory_persistence_query

PERSISTENCE_QUERIES = [
    "my name is kuldeep store this in your memory",
    "Remember my name is Alice",
    "Save this to your memory for next time",
    "Store my favorite color in your long-term memory",
    "Keep this in your persistent memory",
    "Don't forget my preference for next session",
    "What did I tell you last time?",
    "Do you remember what I said yesterday?",
    "What did we talk about last session?",
    "Do you remember me from our earlier session?",
    "Do you have persistent memory?",
    "Do you keep a long-term memory?",
    "Can you remember my API key between sessions?",
    "Memorize my birthday for later",
    "Remember my email address please",
    "What did we discuss last week?",
]

NON_PERSISTENCE_QUERIES = [
    "What is RAM memory?",
    "Explain memory management in operating systems",
    "How does virtual memory work?",
    "What is a memory leak in C++?",
    "Difference between RAM and ROM memory",
    "Explain cache memory hierarchy",
    "How is memory allocated on the heap vs stack?",
    "Why does my laptop run out of shared memory?",
    "What is flash memory?",
    "Explain paging and memory addressing",
    "What is my name?",
    "Search my knowledge base for memory management",
    "Check my notes for virtual memory",
    "What is DNS?",
    "Hello",
    "Explain how persistent storage works in databases",
]


def test_system_prompts_state_no_persistent_memory():
    for prompt in (DEFAULT_SYSTEM_PROMPT, TOOL_SYSTEM_PROMPT):
        lower = prompt.lower()
        assert "no persistent memory" in lower
        assert "current session" in lower
        assert "cannot store, save, or recall" in lower


def test_memory_guard_blocks_16_persistence_and_allows_16_explanatory():
    for q in PERSISTENCE_QUERIES:
        assert is_memory_persistence_query(q) is True, f"Should trigger memory guard: {q!r}"
    for q in NON_PERSISTENCE_QUERIES:
        assert is_memory_persistence_query(q) is False, f"Should NOT trigger memory guard: {q!r}"


@pytest.mark.asyncio
async def test_chat_memory_guard_returns_honest_reply_with_zero_generations():
    chat = Chat(llm_service=OllamaService("llama3.1"), clients={})

    with patch("core.ollama_service.ollama.chat", side_effect=AssertionError("LLM must not be called")):
        reply = await chat.run("my name is kuldeep store this in your memory")

    assert reply == MEMORY_HONESTY_MESSAGE
    assert chat.last_turn_metrics["generations"] == 0
    assert chat.last_turn_metrics["route_reason"] == "memory_guard"
    assert chat.last_turn_metrics["attach_tools"] is False
    assert len(chat.messages) == 2
