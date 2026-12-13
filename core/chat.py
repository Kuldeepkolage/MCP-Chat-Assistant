import asyncio
import os
import threading
import uuid
from typing import Optional

from core.ollama_service import OllamaService
from core.router import route_query
from core.tools import ToolManager
from mcp_client import MCPClient

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise local AI assistant. "
    "Answer directly using your knowledge and the conversation context."
)

TOOL_SYSTEM_PROMPT = (
    "You are a helpful local AI assistant with access to document and knowledge-base tools.\n"
    "- Use read_doc_contents or edit_document only for named documents not already provided in context.\n"
    "- Use search_knowledge_base for facts from the loaded knowledge base (prefer top_k=3).\n"
    "- For knowledge-base answers: use only retrieved chunks, separate document facts from general background, "
    "never invent numbers, and state explicitly which values are missing if a calculation lacks inputs.\n"
    "- Answer general parts of a question directly without mentioning the knowledge base."
)


class Chat:
    MAX_TOOL_ITERATIONS = 10
    MAX_HISTORY_MESSAGES = 20

    def __init__(
        self,
        llm_service: OllamaService,
        clients: dict[str, MCPClient],
        system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = MAX_TOOL_ITERATIONS,
        request_timeout: Optional[float] = None,
        max_history_messages: int = MAX_HISTORY_MESSAGES,
    ):
        self.llm_service: OllamaService = llm_service
        self.clients: dict[str, MCPClient] = clients
        self.system_prompt: Optional[str] = system_prompt
        self.max_iterations: int = max_iterations
        self.max_history_messages: int = max_history_messages
        if request_timeout is not None:
            self.request_timeout: float = request_timeout
        else:
            self.request_timeout = float(os.getenv("OLLAMA_TIMEOUT", "180"))
        self.inactivity_timeout: float = float(
            os.getenv("OLLAMA_INACTIVITY_TIMEOUT", "60")
        )
        self.messages: list = []
        self._active_request_id: Optional[str] = None

    def _trim_history(self) -> None:
        """Keep recent conversation turns within max_history_messages, starting on a user turn."""
        if self.max_history_messages <= 0 or len(self.messages) <= self.max_history_messages:
            return
        trimmed = self.messages[-self.max_history_messages :]
        for idx, msg in enumerate(trimmed):
            if msg.get("role") == "user":
                self.messages = trimmed[idx:]
                return
        self.messages = trimmed

    async def _process_query(self, query: str):
        self.messages.append({"role": "user", "content": query})

    async def run(
        self,
        query: str,
    ) -> str:
        final_text_response = ""
        request_id = uuid.uuid4().hex[:8]
        self._active_request_id = request_id
        cancel_event = threading.Event()
        history_checkpoint = len(self.messages)

        try:
            await self._process_query(query)
            self._trim_history()
            # Re-anchor checkpoint after trimming if history was trimmed before appending the new turn
            history_checkpoint = min(history_checkpoint, len(self.messages) - 1)
            if history_checkpoint < 0:
                history_checkpoint = 0

            injected_docs: set[str] = getattr(self, "_last_injected_docs", set())
            is_command: bool = getattr(self, "_last_was_command", False)
            available_doc_ids: list[str] = []
            if hasattr(self, "list_docs_ids"):
                try:
                    available_doc_ids = await self.list_docs_ids()
                except Exception:
                    available_doc_ids = []

            route = route_query(
                query=query,
                available_doc_ids=available_doc_ids,
                injected_docs=injected_docs,
                is_command=is_command,
            )
            tools = await ToolManager.get_all_tools(self.clients) if route.attach_tools else []

            active_system_prompt = self.system_prompt
            if route.attach_tools and self.system_prompt == DEFAULT_SYSTEM_PROMPT:
                active_system_prompt = TOOL_SYSTEM_PROMPT

            if os.getenv("DEBUG_LLM") == "1":
                print(
                    f"[DEBUG_LLM] req={request_id} route attach_tools={route.attach_tools} "
                    f"reason={route.reason} injected_docs={sorted(injected_docs)}"
                )

            effective_inactivity = min(self.inactivity_timeout, self.request_timeout)

            response = None
            for iteration in range(1, self.max_iterations + 1):
                if os.getenv("DEBUG_LLM") == "1":
                    print(f"[DEBUG_LLM] req={request_id} chat iteration={iteration}/{self.max_iterations}")
                try:
                    response = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.llm_service.chat,
                            messages=list(self.messages),
                            system=active_system_prompt,
                            tools=tools or None,
                            stream=True,
                            cancel_event=cancel_event,
                            inactivity_timeout=effective_inactivity,
                            request_id=request_id,
                        ),
                        timeout=self.request_timeout,
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    cancel_event.set()
                    self.messages = self.messages[:history_checkpoint]
                    return (
                        f"Request timed out after waiting {self.request_timeout:.0f}s "
                        f"for model '{self.llm_service.model}'."
                    )

                if cancel_event.is_set() or self._active_request_id != request_id:
                    self.messages = self.messages[:history_checkpoint]
                    return ""

                self.llm_service.add_assistant_message(self.messages, response)

                tool_calls = self.llm_service.get_tool_calls(response) if tools else []
                if not tool_calls and tools:
                    tool_calls = ToolManager.extract_tool_calls_from_content(
                        self.llm_service.text_from_message(response),
                        tools,
                    )
                    if tool_calls:
                        # Attach detected tool_calls to the recorded assistant turn
                        if self.messages and self.messages[-1].get("role") == "assistant":
                            self.messages[-1]["tool_calls"] = tool_calls

                if tool_calls:
                    pre_text = self.llm_service.text_from_message(response)
                    if pre_text and not self.llm_service.get_tool_calls(response):
                        # Don't echo raw JSON tool-call text to user when handled as a tool call
                        pass
                    elif pre_text:
                        print(pre_text)

                    tool_messages = await ToolManager.execute_tool_requests(
                        self.clients,
                        response,
                        tool_calls_override=tool_calls,
                        blocked_read_docs=injected_docs,
                    )
                    if cancel_event.is_set() or self._active_request_id != request_id:
                        self.messages = self.messages[:history_checkpoint]
                        return ""
                    if os.getenv("DEBUG_LLM") == "1":
                        print(f"[DEBUG_LLM] tool_messages={tool_messages}")
                    self.messages.extend(tool_messages)
                    continue

                final_text_response = self.llm_service.text_from_message(response)
                break
            else:
                final_text_response = (
                    f"Stopped after reaching the maximum of {self.max_iterations} "
                    "tool-calling iterations without a final response."
                )

            return final_text_response
        except (asyncio.CancelledError, KeyboardInterrupt):
            cancel_event.set()
            self.messages = self.messages[:history_checkpoint]
            raise