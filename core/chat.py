from core.ollama_service import OllamaService
from mcp_client import MCPClient
from core.tools import ToolManager


class Chat:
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

        while True:
            response = self.llm_service.chat(
                messages=self.messages,
                tools=await ToolManager.get_all_tools(self.clients),
            )

            # Add assistant response to memory
            self.llm_service.add_assistant_message(self.messages, response)

            # ✅ FIX: Ollama returns string, not object
            if isinstance(response, str):
                final_text_response = response
                break

            # (Optional safety if you switch back to API later)
            if hasattr(response, "stop_reason") and response.stop_reason == "tool_use":
                print(self.llm_service.text_from_message(response))
                tool_result_parts = await ToolManager.execute_tool_requests(
                    self.clients, response
                )

                self.llm_service.add_user_message(
                    self.messages, tool_result_parts
                )
            else:
                final_text_response = self.llm_service.text_from_message(
                    response
                )
                break

        return final_text_response