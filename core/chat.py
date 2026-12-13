import os
from core.ollama_service import OllamaService
from mcp_client import MCPClient
from core.tools import ToolManager


class Chat:
    MAX_TOOL_ITERATIONS = 10

    def __init__(self, llm_service: OllamaService, clients: dict[str, MCPClient]):
        self.llm_service: OllamaService = llm_service
        self.clients: dict[str, MCPClient] = clients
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

        for iteration in range(1, self.MAX_TOOL_ITERATIONS + 1):
            if os.getenv("DEBUG_LLM") == "1":
                print(f"[DEBUG_LLM] chat iteration={iteration}/{self.MAX_TOOL_ITERATIONS}")
            response = self.llm_service.chat(
                messages=self.messages,
                tools=tools,
            )

            self.llm_service.add_assistant_message(self.messages, response)

            tool_calls = self.llm_service.get_tool_calls(response)
            if tool_calls:
                pre_text = self.llm_service.text_from_message(response)
                if pre_text:
                    print(pre_text)

                tool_messages = await ToolManager.execute_tool_requests(
                    self.clients, response
                )
                if os.getenv("DEBUG_LLM") == "1":
                    print(f"[DEBUG_LLM] tool_messages={tool_messages}")
                self.messages.extend(tool_messages)
                continue

            final_text_response = self.llm_service.text_from_message(response)
            break
        else:
            final_text_response = (
                self.llm_service.text_from_message(response)
                or "Reached maximum tool-calling iterations without a final response."
            )

        return final_text_response