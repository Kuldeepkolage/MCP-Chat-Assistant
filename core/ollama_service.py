import os
import time
from typing import Any
import ollama


class OllamaService:
    def __init__(self, model: str = "llama3.1"):
        self.model = model or "llama3.1"

    def add_user_message(self, messages: list, message):
        if isinstance(message, list):
            messages.extend(message)
            return
        content = message if isinstance(message, str) else getattr(message, "content", str(message))
        messages.append({"role": "user", "content": content})

    def add_assistant_message(self, messages: list, message):
        if isinstance(message, str):
            messages.append({"role": "assistant", "content": message})
            return

        msg_obj = getattr(message, "message", None)
        if msg_obj is None and isinstance(message, dict):
            msg_obj = message.get("message", message)
        if msg_obj is None:
            msg_obj = message

        content = (
            msg_obj.get("content", "")
            if isinstance(msg_obj, dict)
            else getattr(msg_obj, "content", "")
        ) or ""

        entry: dict[str, Any] = {"role": "assistant", "content": content}

        raw_tool_calls = (
            msg_obj.get("tool_calls")
            if isinstance(msg_obj, dict)
            else getattr(msg_obj, "tool_calls", None)
        )
        if raw_tool_calls:
            serialized_calls = []
            for tc in raw_tool_calls:
                if isinstance(tc, dict):
                    serialized_calls.append(tc)
                else:
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        serialized_calls.append(
                            {
                                "function": {
                                    "name": fn.name,
                                    "arguments": dict(fn.arguments or {}),
                                }
                            }
                        )
            if serialized_calls:
                entry["tool_calls"] = serialized_calls

        messages.append(entry)

    def get_tool_calls(self, message) -> list:
        if isinstance(message, str):
            return []
        msg_obj = getattr(message, "message", None)
        if msg_obj is None and isinstance(message, dict):
            msg_obj = message.get("message", message)
        if msg_obj is None:
            return []
        tool_calls = (
            msg_obj.get("tool_calls")
            if isinstance(msg_obj, dict)
            else getattr(msg_obj, "tool_calls", None)
        )
        return list(tool_calls) if tool_calls else []

    def text_from_message(self, message) -> str:
        if isinstance(message, str):
            return message
        msg_obj = getattr(message, "message", None)
        if msg_obj is None and isinstance(message, dict):
            msg_obj = message.get("message", message)
        if msg_obj is None:
            return ""
        content = (
            msg_obj.get("content", "")
            if isinstance(msg_obj, dict)
            else getattr(msg_obj, "content", "")
        )
        return content or ""

    def chat(
        self,
        messages,
        system=None,
        temperature=None,
        stop_sequences=None,
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ):
        request_messages = list(messages)
        if system:
            request_messages = [{"role": "system", "content": system}] + request_messages

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": request_messages,
        }
        if tools:
            kwargs["tools"] = tools

        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if stop_sequences:
            options["stop"] = stop_sequences
        if options:
            kwargs["options"] = options

        start = time.perf_counter()
        debug = os.getenv("DEBUG_LLM") == "1"
        if debug:
            tool_names = [
                t.get("function", {}).get("name") if isinstance(t, dict) else getattr(t, "name", str(t))
                for t in (tools or [])
            ]
            print(f"[DEBUG_LLM] -> model={self.model} tools={tool_names}")
            print(f"[DEBUG_LLM] -> messages={request_messages}")

        response = ollama.chat(**kwargs)

        if debug:
            elapsed = time.perf_counter() - start
            print(
                f"[DEBUG_LLM] <- elapsed={elapsed:.2f}s "
                f"content={self.text_from_message(response)!r} "
                f"tool_calls={self.get_tool_calls(response)!r}"
            )
        return response