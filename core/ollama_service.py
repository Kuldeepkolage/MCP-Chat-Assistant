import os
import queue
import threading
import time
from typing import Any, Optional
import ollama
from ollama._types import ChatResponse, Message


class OllamaService:
    def __init__(
        self,
        model: str = "llama3.1",
        keep_alive: Optional[str] = None,
    ):
        self.model = model or "llama3.1"
        self.keep_alive = keep_alive or os.getenv("OLLAMA_KEEP_ALIVE", "10m")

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

    @staticmethod
    def _consume_stream(
        stream_iter: Any,
        model: str,
        cancel_event: Optional[threading.Event] = None,
        inactivity_timeout: Optional[float] = None,
    ) -> ChatResponse:
        """Consume an Ollama chat stream with inactivity timeout and cancellation support."""
        q: queue.Queue[tuple[str, Any]] = queue.Queue()

        def _reader():
            try:
                for chunk in stream_iter:
                    if cancel_event and cancel_event.is_set():
                        break
                    q.put(("chunk", chunk))
                q.put(("done", None))
            except Exception as exc:
                q.put(("error", exc))

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        content_parts: list[str] = []
        tool_calls: list[Any] = []
        last_chunk: Any = None
        last_activity = time.monotonic()

        try:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise TimeoutError("Ollama request cancelled.")
                try:
                    kind, payload = q.get(timeout=0.02)
                except queue.Empty:
                    if (
                        inactivity_timeout is not None
                        and (time.monotonic() - last_activity) > inactivity_timeout
                    ):
                        if cancel_event:
                            cancel_event.set()
                        raise TimeoutError(
                            f"Ollama stream inactive for more than {inactivity_timeout:.1f}s."
                        )
                    continue

                if kind == "done":
                    break
                if kind == "error":
                    raise payload

                last_activity = time.monotonic()
                last_chunk = payload
                msg = getattr(payload, "message", None)
                if msg is None and isinstance(payload, dict):
                    msg = payload.get("message", {})
                if msg is not None:
                    piece = (
                        msg.get("content", "")
                        if isinstance(msg, dict)
                        else getattr(msg, "content", "")
                    ) or ""
                    if piece:
                        content_parts.append(piece)
                    tcs = (
                        msg.get("tool_calls")
                        if isinstance(msg, dict)
                        else getattr(msg, "tool_calls", None)
                    )
                    if tcs:
                        tool_calls.extend(tcs)
        finally:
            close_fn = getattr(stream_iter, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        extra: dict[str, Any] = {}
        for attr in (
            "load_duration",
            "prompt_eval_count",
            "prompt_eval_duration",
            "eval_count",
            "eval_duration",
            "total_duration",
        ):
            val = (
                last_chunk.get(attr)
                if isinstance(last_chunk, dict)
                else getattr(last_chunk, attr, None)
            )
            if val is not None:
                extra[attr] = val

        return ChatResponse(
            model=model,
            message=Message(
                role="assistant",
                content="".join(content_parts),
                tool_calls=tool_calls or None,
            ),
            **extra,
        )

    def chat(
        self,
        messages,
        system=None,
        temperature=None,
        stop_sequences=None,
        tools=None,
        thinking=False,
        thinking_budget=1024,
        stream: bool = False,
        cancel_event: Optional[threading.Event] = None,
        inactivity_timeout: Optional[float] = None,
        request_id: Optional[str] = None,
    ):
        request_messages = list(messages)
        if system:
            request_messages = [{"role": "system", "content": system}] + request_messages

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": request_messages,
            "keep_alive": self.keep_alive,
        }
        if tools:
            kwargs["tools"] = tools
        if stream:
            kwargs["stream"] = True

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
            req_tag = f" req={request_id}" if request_id else ""
            print(f"[DEBUG_LLM] ->{req_tag} model={self.model} tools={tool_names}")
            print(f"[DEBUG_LLM] -> messages={request_messages}")

        raw_response = ollama.chat(**kwargs)

        if (
            stream
            and not isinstance(raw_response, (ChatResponse, dict))
            and getattr(raw_response, "message", None) is None
            and hasattr(raw_response, "__iter__")
        ):
            response = self._consume_stream(
                raw_response,
                model=self.model,
                cancel_event=cancel_event,
                inactivity_timeout=inactivity_timeout,
            )
        else:
            response = raw_response

        if debug:
            elapsed = time.perf_counter() - start
            print(
                f"[DEBUG_LLM] <- elapsed={elapsed:.2f}s "
                f"content={self.text_from_message(response)!r} "
                f"tool_calls={self.get_tool_calls(response)!r}"
            )
        return response