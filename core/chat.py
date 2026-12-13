import asyncio
import os
from typing import Optional

from core.ollama_service import OllamaService
from mcp_client import MCPClient
from core.tools import ToolManager

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful local AI assistant.\n"
    "- Answer greetings, casual conversation, and general questions directly WITHOUT calling any tools.\n"
    "- If document content is already provided in <context>, answer directly from it WITHOUT calling tools.\n"
    "- Use read_doc_contents or edit_document only when asked to read or edit a specific document not already provided.\n"
    "- Use search_knowledge_base ONLY for questions seeking facts from the loaded knowledge base documents (prefer top_k=3)."
)


class Chat:
    MAX_TOOL_ITERATIONS = 10

    def __init__(
        self,
        llm_service: OllamaService,
        clients: dict[str, MCPClient],
        system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = MAX_TOOL_ITERATIONS,
        request_timeout: Optional[float] = None,
    ):
        self.llm_service: OllamaService = llm_service
        self.clients: dict[str, MCPClient] = clients
        self.system_prompt: Optional[str] = system_prompt
        self.max_iterations: int = max_iterations
        if request_timeout is not None:
            self.request_timeout: float = request_timeout
        else:
            self.request_timeout = float(os.getenv("OLLAMA_TIMEOUT", "180"))
        self.messages: list = []

    async def _process_query(self, query: str):
        self.messages.append({"role": "user", "content": query})

    async def run(
        self,
        query: str,
    ) -> str:
        final_text_response = ""

        await self._process_query(query)
        tools = await ToolManager.get_all_tools(self.clients)

        response = None
        for iteration in range(1, self.max_iterations + 1):
            if os.getenv("DEBUG_LLM") == "1":
                print(f"[DEBUG_LLM] chat iteration={iteration}/{self.max_iterations}")
            try:
                response = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.llm_service.chat,
                        messages=self.messages,
                        system=self.system_prompt,
                        tools=tools,
                    ),
                    timeout=self.request_timeout,
                )
            except asyncio.TimeoutError:
                return (
                    f"Request timed out after waiting {self.request_timeout:.0f}s "
                    f"for model '{self.llm_service.model}'."
                )

            self.llm_service.add_assistant_message(self.messages, response)

            tool_calls = self.llm_service.get_tool_calls(response)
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
                )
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