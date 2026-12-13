import json
import math
from typing import Any, Optional
import jsonschema
from mcp.types import TextContent
from core.grounding import GROUNDING_NOTE, NO_RESULTS_MESSAGE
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
    async def _find_client_and_schema(
        cls, clients: list[MCPClient], tool_name: str
    ) -> tuple[Optional[MCPClient], Optional[dict[str, Any]]]:
        """Finds the first client that has the specified tool and returns (client, inputSchema)."""
        for client in clients:
            try:
                tools = await client.list_tools()
            except Exception:
                continue
            tool = next((t for t in tools if t.name == tool_name), None)
            if tool:
                return client, getattr(tool, "inputSchema", None)
        return None, None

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
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                return name, {"__invalid_raw_args__": raw_args}
            if not isinstance(parsed, dict):
                return name, {"__invalid_raw_args__": raw_args}
            args = parsed
        elif raw_args is None:
            args = {}
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            args = {"__invalid_raw_args__": raw_args}

        return name, args

    @staticmethod
    def _strip_code_fence(content: str) -> str:
        """Strip a single outer markdown code fence if the entire message is fenced."""
        stripped = content.strip()
        if stripped.startswith("```") and stripped.endswith("```"):
            first_nl = stripped.find("\n")
            if first_nl != -1:
                inner = stripped[first_nl + 1 : -3].strip()
                return inner
        return stripped

    @classmethod
    def extract_tool_calls_from_content(
        cls,
        content: str,
        available_tools: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Allow a plain-text JSON tool call ONLY when tools were attached and the entire message is one valid JSON tool object."""
        if not available_tools or not content:
            return []

        cleaned = cls._strip_code_fence(content)
        if not (cleaned.startswith("{") and cleaned.endswith("}")):
            return []

        schema_by_name: dict[str, dict[str, Any]] = {}
        for tool in available_tools:
            fn = tool.get("function", {}) if isinstance(tool, dict) else {}
            name = fn.get("name")
            if name:
                schema_by_name[name] = fn.get("parameters") or {"type": "object"}

        if not schema_by_name:
            return []

        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            return []

        if not isinstance(obj, dict):
            return []

        if "function" in obj and isinstance(obj["function"], dict):
            fn_obj = obj["function"]
            tool_name = fn_obj.get("name")
            raw_args = fn_obj.get("arguments", fn_obj.get("parameters"))
        else:
            tool_name = obj.get("name")
            raw_args = obj.get("arguments", obj.get("parameters"))

        if not isinstance(tool_name, str) or tool_name not in schema_by_name:
            return []
        if not isinstance(raw_args, dict):
            return []

        try:
            jsonschema.validate(instance=raw_args, schema=schema_by_name[tool_name])
        except jsonschema.ValidationError:
            return []

        return [
            {
                "function": {
                    "name": tool_name,
                    "arguments": raw_args,
                }
            }
        ]

    @staticmethod
    def validate_and_normalize_args(
        tool_name: str,
        tool_input: dict[str, Any],
        schema: Optional[dict[str, Any]] = None,
        top_k_min: int = 1,
        top_k_max: int = 5,
    ) -> tuple[dict[str, Any], Optional[str]]:
        """Validate tool arguments against schema and coerce/clamp top_k to [1, 5]."""
        if "__invalid_raw_args__" in tool_input:
            return tool_input, f"Invalid arguments for '{tool_name}': arguments must be a JSON object."

        args = dict(tool_input)

        if "top_k" in args:
            raw_k = args["top_k"]
            if raw_k is None or isinstance(raw_k, bool):
                return args, (
                    f"Invalid arguments for '{tool_name}': 'top_k' must be an integer, "
                    f"got {type(raw_k).__name__}."
                )
            if isinstance(raw_k, int):
                k = raw_k
            elif isinstance(raw_k, float):
                if math.isnan(raw_k) or math.isinf(raw_k):
                    return args, f"Invalid arguments for '{tool_name}': 'top_k' must be a finite number."
                k = int(raw_k)
            elif isinstance(raw_k, str):
                stripped = raw_k.strip()
                if not stripped:
                    return args, f"Invalid arguments for '{tool_name}': 'top_k' cannot be empty."
                try:
                    k = int(stripped)
                except ValueError:
                    try:
                        fval = float(stripped)
                    except ValueError:
                        return args, (
                            f"Invalid arguments for '{tool_name}': 'top_k' must be an integer, "
                            f"got {raw_k!r}."
                        )
                    if math.isnan(fval) or math.isinf(fval):
                        return args, f"Invalid arguments for '{tool_name}': 'top_k' must be a finite number."
                    k = int(fval)
            else:
                return args, (
                    f"Invalid arguments for '{tool_name}': 'top_k' must be an integer, "
                    f"got {type(raw_k).__name__}."
                )

            args["top_k"] = max(top_k_min, min(top_k_max, k))

        if schema:
            try:
                jsonschema.validate(instance=args, schema=schema)
            except jsonschema.ValidationError as exc:
                return args, f"Invalid arguments for '{tool_name}': {exc.message}"

        if tool_name == "edit_document":
            old_str = args.get("old_str")
            if not isinstance(old_str, str) or not old_str.strip():
                return args, (
                    "Invalid arguments for 'edit_document': old_str is empty. "
                    "Read the document first with read_doc_contents and pass an exact non-empty existing snippet as old_str."
                )

        return args, None

    @classmethod
    async def execute_tool_requests(
        cls,
        clients: dict[str, MCPClient],
        response: Any,
        tool_calls_override: Optional[list[Any]] = None,
        blocked_read_docs: Optional[set[str]] = None,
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
            client, schema = await cls._find_client_and_schema(client_list, tool_name)

            if client is None:
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": f"Error: Could not find tool '{tool_name}'.",
                    }
                )
                continue

            if (
                tool_name == "read_doc_contents"
                and blocked_read_docs
                and str(tool_input.get("doc_id", "")).lower() in blocked_read_docs
            ):
                doc_id = tool_input.get("doc_id", "")
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": (
                            f"Notice: '{doc_id}' is already provided in the conversation context; "
                            "answer directly from that content without re-reading."
                        ),
                    }
                )
                continue

            normalized_input, validation_err = cls.validate_and_normalize_args(
                tool_name, tool_input, schema
            )
            if validation_err is not None:
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": f"Tool error: {validation_err}",
                    }
                )
                continue

            try:
                tool_output = await client.call_tool(tool_name, normalized_input)
                items = getattr(tool_output, "content", None) or []
                parts = [
                    item.text if isinstance(item, TextContent) else str(item)
                    for item in items
                ]
                content_text = "\n".join(parts) if parts else "Tool executed successfully."
                if getattr(tool_output, "isError", False):
                    content_text = f"Tool error: {content_text}"
                elif tool_name == "search_knowledge_base" and content_text.strip() == "[]":
                    content_text = NO_RESULTS_MESSAGE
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