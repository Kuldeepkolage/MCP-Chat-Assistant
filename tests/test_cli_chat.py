from unittest.mock import AsyncMock

import pytest
from mcp.types import Prompt, PromptArgument, PromptMessage, TextContent
from prompt_toolkit.document import Document

from core.cli import CommandAutoSuggest, UnifiedCompleter
from core.cli_chat import CliChat, convert_prompt_messages_to_message_params
from core.ollama_service import OllamaService


def make_mock_doc_client():
    docs = {
        "deposition.md": "This deposition covers the testimony of Angela Smith, P.E.",
        "plan.md": "The plan outlines the steps for the project's implementation.",
    }

    client = AsyncMock()
    client.list_tools.return_value = []

    async def read_resource(uri: str):
        if uri == "docs://documents":
            return list(docs.keys())
        doc_id = uri.removeprefix("docs://documents/")
        return docs[doc_id]

    async def get_prompt(name: str, args: dict[str, str]):
        doc_id = args["doc_id"]
        return [
            PromptMessage(
                role="user",
                content=TextContent(type="text", text=f"Prompt {name} for {doc_id}"),
            )
        ]

    client.read_resource.side_effect = read_resource
    client.get_prompt.side_effect = get_prompt
    return client


async def test_extract_resources_parses_at_mentions():
    doc_client = make_mock_doc_client()
    chat = CliChat(
        doc_client=doc_client,
        clients={"doc_client": doc_client},
        llm_service=OllamaService("llama3.1"),
    )

    extracted = await chat._extract_resources("Summarize @deposition.md and @missing.md")
    assert '<document id="deposition.md">' in extracted
    assert "Angela Smith" in extracted
    assert "missing.md" not in extracted


async def test_process_query_skips_context_wrapper_when_no_at_mention():
    doc_client = make_mock_doc_client()
    chat = CliChat(
        doc_client=doc_client,
        clients={"doc_client": doc_client},
        llm_service=OllamaService("llama3.1"),
    )

    await chat._process_query("Hello, who are you?")
    assert chat.messages == [{"role": "user", "content": "Hello, who are you?"}]


async def test_process_query_injects_document_context():
    doc_client = make_mock_doc_client()
    chat = CliChat(
        doc_client=doc_client,
        clients={"doc_client": doc_client},
        llm_service=OllamaService("llama3.1"),
    )

    await chat._process_query("Tell me about @plan.md")
    assert len(chat.messages) == 1
    content = chat.messages[0]["content"]
    assert "<query>" in content
    assert "Tell me about @plan.md" in content
    assert '<document id="plan.md">' in content
    assert "implementation" in content


def test_convert_prompt_messages_extracts_text_content():
    msgs = [
        PromptMessage(
            role="user",
            content=TextContent(type="text", text="Reformat deposition.md"),
        )
    ]
    converted = convert_prompt_messages_to_message_params(msgs)
    assert converted == [{"role": "user", "content": "Reformat deposition.md"}]


async def test_command_missing_doc_id_returns_friendly_message():
    doc_client = make_mock_doc_client()
    chat = CliChat(
        doc_client=doc_client,
        clients={"doc_client": doc_client},
        llm_service=OllamaService("llama3.1"),
    )

    assert "Missing document ID" in await chat.run("/format")
    assert "Usage: /format <doc_id>" in await chat.run("/format")
    assert "Please enter a command name" in await chat.run("/")


async def test_summarize_command_loads_prompt_messages():
    doc_client = make_mock_doc_client()
    chat = CliChat(
        doc_client=doc_client,
        clients={"doc_client": doc_client},
        llm_service=OllamaService("llama3.1"),
    )

    handled = await chat._process_command("/summarize deposition.md")
    assert handled is True
    assert chat.messages == [{"role": "user", "content": "Prompt summarize for deposition.md"}]


def test_cli_completer_and_autosuggest_with_string_resources():
    prompts = [
        Prompt(name="format", description="Format doc", arguments=[PromptArgument(name="doc_id")]),
        Prompt(name="help", description="No args", arguments=[]),
    ]
    completer = UnifiedCompleter()
    completer.update_prompts(prompts)
    completer.update_resources(["deposition.md", "plan.md"])

    at_matches = [c.text for c in completer.get_completions(Document("@dep", 4), None)]
    assert at_matches == ["deposition.md"]

    cmd_arg_matches = [c.text for c in completer.get_completions(Document("/format pl", 10), None)]
    assert cmd_arg_matches == ["plan.md"]

    suggester = CommandAutoSuggest(prompts)
    assert suggester.get_suggestion(None, Document("/format", 7)).text == " doc_id"
    assert suggester.get_suggestion(None, Document("/help", 5)) is None
