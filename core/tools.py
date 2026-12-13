import json
from typing import Any, Optional
import jsonschema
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
    def extract_tool_calls_from_content(
        cls,
        content: str,
        available_tools: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Detect JSON tool calls embedded in assistant text if name and schema match connected tools."""
        if not content or "{" not in content:
            return []

        schema_by_name: dict[str, dict[str, Any]] = {}
        for tool in available_tools:
            fn = tool.get("function", {}) if isinstance(tool, dict) else {}
            name = fn.get("name")
            if name:
                schema_by_name[name] = fn.get("parameters") or {"type": "object"}

        if not schema_by_name:
            return []

        decoder = json.JSONDecoder()
        detected: list[dict[str, Any]] = []
        idx = 0
        length = len(content)

        while idx < length:
            brace_pos = content.find("{", idx)
            if brace_pos == -1:
                break
            try:
                obj, end_pos = decoder.raw_decode(content, brace_pos)
            except json.JSONDecodeError:
                idx = brace_pos + 1
                continue

            idx = end_pos
            if not isinstance(obj, dict):
                continue

            if "function" in obj and isinstance(obj["function"], dict):
                fn_obj = obj["function"]
                tool_name = fn_obj.get("name")
                raw_args = fn_obj.get("arguments", fn_obj.get("parameters"))
            else:
                tool_name = obj.get("name")
                raw_args = obj.get("arguments", obj.get("parameters"))

            if not isinstance(tool_name, str) or tool_name not in schema_by_name:
                continue
            if not isinstance(raw_args, dict):
                continue

            try:
                jsonschema.validate(instance=raw_args, schema=schema_by_name[tool_name])
            except jsonschema.ValidationError:
                continue

            detected.append(
                {
                    "function": {
                        "name": tool_name,
                        "arguments": raw_args,
                    }
                }
            )

        return detected

    @classmethod
    async def execute_tool_requests(
        cls,
        clients: dict[str, MCPClient],
        response: Any,
        tool_calls_override: Optional[list[Any]] = None,
    ) -> list[dict[str, str]]:
        """Execute all Ollama tool calls against MCP clients and return tool messages."""
        tool_calls = (
            list(tool_calls_override)
            if tool_calls_override is not None
            else cls._extract_tool_calls(response)
        )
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