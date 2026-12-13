from unittest.mock import patch

from ollama._types import ChatResponse, Message

from core.chat import Chat, DEFAULT_SYSTEM_PROMPT, TOOL_SYSTEM_PROMPT
from core.ollama_service import OllamaService
from core.router import REALTIME_REFUSAL_MESSAGE, is_realtime_query


def test_system_prompts_have_no_misleading_local_word_and_include_grounding():
    assert "local" not in DEFAULT_SYSTEM_PROMPT.lower()
    assert "local" not in TOOL_SYSTEM_PROMPT.lower()
    assert "no internet access" in DEFAULT_SYSTEM_PROMPT.lower()
    assert "never invent real-time facts" in DEFAULT_SYSTEM_PROMPT.lower()


def test_realtime_guard_blocks_15_live_queries_and_allows_15_explanatory():
    live_queries = [
        "How is the weather?",
        "What is the weather in Mumbai today?",
        "Weather forecast for Delhi tomorrow",
        "What's the weather now?",
        "What is the latest news today?",
        "Show me today's breaking news",
        "What is the Apple stock price?",
        "Current Bitcoin price",
        "What is the price of gold?",
        "What is the USD to INR exchange rate today?",
        "What time is it?",
        "What is today's date?",
        "Who won tonight's cricket match?",
        "Live sports scores today",
        "How is traffic now on the highway?",
    ]
    explanatory_queries = [
        "Explain how weather forecasting works",
        "What is a stock price?",
        "History of the news industry",
        "Explain how exchange rates are determined",
        "How do time zones work?",
        "What is a traffic jam model in queuing theory?",
        "Why does rain happen?",
        "Explain how GPS routing works",
        "What is a cryptocurrency blockchain?",
        "Define market capitalization",
        "Explain what DNS is",
        "What is TCP vs UDP?",
        "How does Bayes' theorem work?",
        "What is the capital of Japan?",
        "What does my knowledge base say about weather?",
    ]

    for q in live_queries:
        assert is_realtime_query(q) is True, f"Expected realtime guard to fire for {q!r}"
    for q in explanatory_queries:
        assert is_realtime_query(q) is False, f"Expected realtime guard NOT to fire for {q!r}"


async def test_chat_realtime_guard_returns_canned_reply_with_zero_generations():
    chat = Chat(llm_service=OllamaService("llama3.1"), clients={})
    with patch("core.ollama_service.ollama.chat") as mock_chat:
        ans = await chat.run("How is the weather?")

    mock_chat.assert_not_called()
    assert ans == REALTIME_REFUSAL_MESSAGE
    assert chat.last_turn_metrics["generations"] == 0
    assert chat.last_turn_metrics["route_reason"] == "realtime_guard"
