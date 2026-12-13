import asyncio
import inspect
import os
import sys
from typing import List, Optional
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.auto_suggest import AutoSuggest, Suggestion
from prompt_toolkit.document import Document
from prompt_toolkit.buffer import Buffer

from core.cli_chat import CliChat


class CommandAutoSuggest(AutoSuggest):
    def __init__(self, prompts: List):
        self.prompts = prompts
        self.prompt_dict = {prompt.name: prompt for prompt in prompts}

    def get_suggestion(
        self, buffer: Buffer, document: Document
    ) -> Optional[Suggestion]:
        text = document.text

        if not text.startswith("/"):
            return None

        parts = text[1:].split()

        if len(parts) == 1:
            cmd = parts[0]

            if cmd in self.prompt_dict:
                prompt = self.prompt_dict[cmd]
                if prompt.arguments:
                    return Suggestion(f" {prompt.arguments[0].name}")

        return None


class UnifiedCompleter(Completer):
    def __init__(self):
        self.prompts = []
        self.prompt_dict = {}
        self.resources = []

    def update_prompts(self, prompts: List):
        self.prompts = prompts
        self.prompt_dict = {prompt.name: prompt for prompt in prompts}

    def update_resources(self, resources: List):
        self.resources = resources

    def get_completions(self, document, complete_event):
        text = document.text
        text_before_cursor = document.text_before_cursor

        if "@" in text_before_cursor:
            last_at_pos = text_before_cursor.rfind("@")
            prefix = text_before_cursor[last_at_pos + 1 :]

            for resource_id in self.resources:
                if resource_id.lower().startswith(prefix.lower()):
                    yield Completion(
                        resource_id,
                        start_position=-len(prefix),
                        display=resource_id,
                        display_meta="Resource",
                    )
            return

        if text.startswith("/"):
            parts = text[1:].split()

            if len(parts) <= 1 and not text.endswith(" "):
                cmd_prefix = parts[0] if parts else ""

                for prompt in self.prompts:
                    if prompt.name.startswith(cmd_prefix):
                        yield Completion(
                            prompt.name,
                            start_position=-len(cmd_prefix),
                            display=f"/{prompt.name}",
                            display_meta=prompt.description or "",
                        )
                return

            if len(parts) == 1 and text.endswith(" "):
                cmd = parts[0]

                if cmd in self.prompt_dict:
                    for id in self.resources:
                        yield Completion(
                            id,
                            start_position=0,
                            display=id,
                        )
                return

            if len(parts) >= 2 and not text.endswith(" "):
                doc_prefix = parts[-1]

                for resource_id in self.resources:
                    if resource_id.lower().startswith(doc_prefix.lower()):
                        yield Completion(
                            resource_id,
                            start_position=-len(doc_prefix),
                            display=resource_id,
                        )
                return


class CliApp:
    def __init__(self, agent: CliChat, input=None, output=None, stream_output: Optional[bool] = None):
        self.agent = agent
        if stream_output is not None:
            self.stream_output = stream_output
        else:
            self.stream_output = os.getenv("STREAM_OUTPUT", "1").strip().lower() not in {
                "0",
                "false",
                "no",
                "off",
            }
        self.resources = []
        self.prompts = []

        self.completer = UnifiedCompleter()

        self.command_autosuggester = CommandAutoSuggest([])

        self.kb = KeyBindings()

        @self.kb.add("/")
        def _(event):
            buffer = event.app.current_buffer
            if buffer.document.is_cursor_at_the_end and not buffer.text:
                buffer.insert_text("/")
                buffer.start_completion(select_first=False)
            else:
                buffer.insert_text("/")

        @self.kb.add("@")
        def _(event):
            buffer = event.app.current_buffer
            buffer.insert_text("@")
            if buffer.document.is_cursor_at_the_end:
                buffer.start_completion(select_first=False)

        @self.kb.add(" ")
        def _(event):
            buffer = event.app.current_buffer
            text = buffer.text

            buffer.insert_text(" ")

            if text.startswith("/"):
                parts = text[1:].split()

                if len(parts) == 1:
                    buffer.start_completion(select_first=False)
                elif len(parts) == 2:
                    arg = parts[1]
                    if (
                        "doc" in arg.lower()
                        or "file" in arg.lower()
                        or "id" in arg.lower()
                    ):
                        buffer.start_completion(select_first=False)

        self.history = InMemoryHistory()
        self.session = PromptSession(
            completer=self.completer,
            history=self.history,
            key_bindings=self.kb,
            style=Style.from_dict(
                {
                    "prompt": "#aaaaaa",
                    "completion-menu.completion": "bg:#222222 #ffffff",
                    "completion-menu.completion.current": "bg:#444444 #ffffff",
                }
            ),
            complete_while_typing=True,
            complete_in_thread=True,
            auto_suggest=self.command_autosuggester,
            input=input,
            output=output,
        )

    async def initialize(self):
        await self.refresh_resources()
        await self.refresh_prompts()

    async def refresh_resources(self):
        try:
            self.resources = await self.agent.list_docs_ids()
            self.completer.update_resources(self.resources)
        except Exception as e:
            print(f"Error refreshing resources: {e}")

    async def refresh_prompts(self):
        try:
            self.prompts = await self.agent.list_prompts()
            self.completer.update_prompts(self.prompts)
            self.command_autosuggester = CommandAutoSuggest(self.prompts)
            self.session.auto_suggest = self.command_autosuggester
        except Exception as e:
            print(f"Error refreshing prompts: {e}")

    async def _show_thinking_indicator(self):
        if not sys.stdout.isatty():
            print("Thinking...", flush=True)
            return
        elapsed = 0
        try:
            while True:
                print(f"\rThinking... ({elapsed}s)", end="", flush=True)
                await asyncio.sleep(1)
                elapsed += 1
        except asyncio.CancelledError:
            print("\r" + " " * 24 + "\r", end="", flush=True)
            raise

    async def run(self):
        while True:
            try:
                user_input = await self.session.prompt_async("> ")
                if not user_input.strip():
                    continue

                thinking_task = asyncio.create_task(self._show_thinking_indicator())
                await asyncio.sleep(0)
                streamed_chunks: list[str] = []
                loop = asyncio.get_running_loop()

                def _emit_token(tok: str) -> None:
                    if not tok:
                        return
                    if not streamed_chunks:
                        thinking_task.cancel()
                        print("\nResponse:", flush=True)
                    streamed_chunks.append(tok)
                    print(tok, end="", flush=True)

                def _on_token_threadsafe(tok: str) -> None:
                    try:
                        running = asyncio.get_running_loop()
                    except RuntimeError:
                        running = None
                    if running is loop:
                        _emit_token(tok)
                    else:
                        loop.call_soon_threadsafe(_emit_token, tok)

                try:
                    run_sig = inspect.signature(self.agent.run)
                    if self.stream_output and "on_token" in run_sig.parameters:
                        response = await self.agent.run(user_input, on_token=_on_token_threadsafe)
                    else:
                        response = await self.agent.run(user_input)
                except (KeyboardInterrupt, EOFError, asyncio.CancelledError):
                    raise
                except Exception as exc:
                    response = f"Error: {exc}"
                finally:
                    thinking_task.cancel()
                    try:
                        await thinking_task
                    except asyncio.CancelledError:
                        pass

                if streamed_chunks:
                    streamed_text = "".join(streamed_chunks)
                    if response and response.startswith(streamed_text):
                        remainder = response[len(streamed_text) :]
                        if remainder:
                            print(remainder, end="", flush=True)
                    print()
                else:
                    print(f"\nResponse:\n{response}")

            except (KeyboardInterrupt, EOFError, asyncio.CancelledError):
                print("\nExiting chat.")
                break
