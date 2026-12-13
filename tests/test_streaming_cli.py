import time
from unittest.mock import AsyncMock, patch

from mcp.types import CallToolResult, TextContent, Tool
from ollama._types import ChatResponse, Message
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from core.cli import CliApp
from core.cli_chat import CliChat
from core.ollama_service import OllamaService
from main import parse_args


def _make_stream(chunks):
    for c in chunks:
        yield c


async def test_cli_streams_tokens_as_they_arrive_and_records_full_history(capsys):
    client = AsyncMock()
    client.list_tools.return_value = []
    client.list_prompts.return_value = []

    chunks = [
        ChatResponse(model="llama3.1", message=Message(role="assistant", content="Hello ")),
        ChatResponse(model="llama3.1", message=Message(role="assistant", content="world!")),
    ]
    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))

    with patch("core.ollama_service.ollama.chat", return_value=_make_stream(chunks)):
        with create_pipe_input() as pipe_in:
            app = CliApp(agent=chat, input=pipe_in, output=DummyOutput(), stream_output=True)
            app.session.prompt_async = AsyncMock(side_effect=["Hi", KeyboardInterrupt])
            await app.run()

    out = capsys.readouterr().out
    assert "Thinking..." in out
    assert "Hello world!" in out
    assert chat.messages == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello world!"},
    ]


async def test_cli_streams_tool_call_turn_and_appends_sources(capsys):
    client = AsyncMock()
    client.list_prompts.return_value = []
    client.read_resource.return_value = ["deposition.md"]
    client.list_tools.return_value = [
        Tool(
            name="search_knowledge_base",
            description="Search KB",
            inputSchema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        )
    ]
    client.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text='[{"source": "AIDS2.pdf", "chunk_index": 1, "text": "99%"}]')],
        isError=False,
    )

    tc_stream = _make_stream(
        [
            ChatResponse(
                model="llama3.1",
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="search_knowledge_base",
                                arguments={"query": "diabetes"},
                            )
                        )
                    ],
                ),
            )
        ]
    )
    answer_stream = _make_stream(
        [
            ChatResponse(model="llama3.1", message=Message(role="assistant", content="Accuracy is ")),
            ChatResponse(model="llama3.1", message=Message(role="assistant", content="99%.")),
        ]
    )

    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))
    with patch("core.ollama_service.ollama.chat", side_effect=[tc_stream, answer_stream]):
        with create_pipe_input() as pipe_in:
            app = CliApp(agent=chat, input=pipe_in, output=DummyOutput(), stream_output=True)
            app.session.prompt_async = AsyncMock(
                side_effect=["Search my knowledge base for diabetes", KeyboardInterrupt]
            )
            await app.run()

    out = capsys.readouterr().out
    assert "Accuracy is 99%." in out
    assert "Sources: AIDS2.pdf (chunk 1)" in out


async def test_cli_mid_stream_timeout_rolls_back_and_stays_alive(capsys):
    class MidTimeoutStream:
        def __init__(self):
            self.i = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.i += 1
            if self.i == 1:
                return ChatResponse(model="llama3.1", message=Message(role="assistant", content="Partial "))
            time.sleep(0.25)
            return ChatResponse(model="llama3.1", message=Message(role="assistant", content="never"))

        def close(self):
            pass

    client = AsyncMock()
    client.list_tools.return_value = []
    client.list_prompts.return_value = []
    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))
    chat.request_timeout = 0.08
    chat.inactivity_timeout = 0.05

    with patch("core.ollama_service.ollama.chat", return_value=MidTimeoutStream()):
        with create_pipe_input() as pipe_in:
            app = CliApp(agent=chat, input=pipe_in, output=DummyOutput(), stream_output=True)
            app.session.prompt_async = AsyncMock(side_effect=["Hello", KeyboardInterrupt])
            await app.run()

    out = capsys.readouterr().out
    assert "timed out" in out.lower()
    assert chat.messages == []


def test_no_stream_flag_parses():
    ns = parse_args(["--no-stream"])
    assert ns.no_stream is True
