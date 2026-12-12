import json
from typing import Any, Optional
from mcp.types import TextContent
from mcp_client import MCPClient


class ToolManager:
    @classmethod
    async def get_all_tools(cls, clients: dict[str, MCPClient]) -> list[dict[str, Any]]:
        """Gets all MCP tools formatted for Ollama tool calling."""
        tools: list[dict[str, Any]] = []
        for client in clients.values():
            try:
                tool_models = await client.list_tools()
                tools += [
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description or "",
                            "parameters": t.inputSchema,
                        },
                    }
                    for t in tool_models
                ]
            except Exception:
                pass

        return tools

    @classmethod
    async def _find_client_with_tool(
        cls, clients: list[MCPClient], tool_name: str
    ) -> Optional[MCPClient]:
        """Finds the first client that has the specified tool."""
        for client in clients:
            try:
                tools = await client.list_tools()
            except Exception:
                continue
            tool = next((t for t in tools if t.name == tool_name), None)
            if tool:
                return client
        return None

    @staticmethod
    def _extract_tool_calls(response: Any) -> list[Any]:
        msg = getattr(response, "message", None)
        if msg is None and isinstance(response, dict):
            msg = response.get("message", response)
        if msg is None:
            return []
        tool_calls = (
            msg.get("tool_calls")
            if isinstance(msg, dict)
            else getattr(msg, "tool_calls", None)
        )
        return list(tool_calls) if tool_calls else []

    @staticmethod
    def _parse_tool_call(tool_call: Any) -> tuple[str, dict[str, Any]]:
        fn = (
            tool_call.get("function", {})
            if isinstance(tool_call, dict)
            else getattr(tool_call, "function", None)
        )
        if fn is None:
            return "", {}

        name = fn.get("name", "") if isinstance(fn, dict) else getattr(fn, "name", "")
        raw_args = (
            fn.get("arguments", {})
            if isinstance(fn, dict)
            else getattr(fn, "arguments", {})
        )

        if isinstance(raw_args, str):
            args = json.loads(raw_args) if raw_args.strip() else {}
        elif raw_args is None:
            args = {}
        else:
            args = dict(raw_args)

        return name, args

    @classmethod
    async def execute_tool_requests(
        cls, clients: dict[str, MCPClient], response: Any
    ) -> list[dict[str, str]]:
        """Execute all Ollama tool calls against MCP clients and return tool messages."""
        tool_calls = cls._extract_tool_calls(response)
        if not tool_calls:
            return []

        tool_messages: list[dict[str, str]] = []
        client_list = list(clients.values())

        for tool_call in tool_calls:
            tool_name, tool_input = cls._parse_tool_call(tool_call)
            client = await cls._find_client_with_tool(client_list, tool_name)

            if client is None:
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": f"Error: Could not find tool '{tool_name}'.",
                    }
                )
                continue

            try:
                tool_output = await client.call_tool(tool_name, tool_input)
                items = getattr(tool_output, "content", None) or []
                parts = [
                    item.text if isinstance(item, TextContent) else str(item)
                    for item in items
                ]
                content_text = "\n".join(parts) if parts else "Tool executed successfully."
                if getattr(tool_output, "isError", False):
                    content_text = f"Tool error: {content_text}"
            except Exception as exc:
                content_text = f"Error executing tool '{tool_name}': {exc}"

            tool_messages.append(
                {
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": content_text,
                }
            )

        return tool_messages