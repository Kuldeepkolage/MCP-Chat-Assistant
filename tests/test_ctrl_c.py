import asyncio
from unittest.mock import AsyncMock

from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from core.cli import CliApp


async def test_cli_app_handles_ctrl_c_during_prompt_cleanly(capsys):
    agent = AsyncMock()
    agent.list_docs_ids.return_value = []
    agent.list_prompts.return_value = []

    with create_pipe_input() as pipe_in:
        app = CliApp(agent=agent, input=pipe_in, output=DummyOutput())
        app.session.prompt_async = AsyncMock(side_effect=KeyboardInterrupt)
        await app.run()

    captured = capsys.readouterr()
    assert "Exiting chat." in captured.out
    assert "Traceback" not in captured.err


async def test_cli_app_handles_cancelled_error_while_thinking_cleanly(capsys):
    agent = AsyncMock()
    agent.list_docs_ids.return_value = []
    agent.list_prompts.return_value = []
    agent.run.side_effect = asyncio.CancelledError

    with create_pipe_input() as pipe_in:
        app = CliApp(agent=agent, input=pipe_in, output=DummyOutput())
        app.session.prompt_async = AsyncMock(return_value="Tell me about @deposition.md")
        await app.run()

    captured = capsys.readouterr()
    assert "Thinking..." in captured.out
    assert "Exiting chat." in captured.out
    assert "Traceback" not in captured.err


async def test_mcp_client_cleanup_suppresses_cancel_scope_teardown_error():
    from mcp_client import MCPClient

    client = MCPClient(command="python", args=["mcp_server.py"])

    async def broken_aclose():
        raise RuntimeError("Attempted to exit cancel scope in a different task than it was entered in")

    client._exit_stack.aclose = broken_aclose  # type: ignore[method-assign]
    await client.cleanup()
    assert client._session is None
