import asyncio
import json
import os
import threading
import time
import traceback
import uuid
from typing import Any, Callable, Optional

from core.grounding import (
    PRACTICE_QUESTIONS_NOTE,
    chunks_look_like_question_list,
    find_ungrounded_numbers,
    format_kb_sources,
)
from core.ollama_service import OllamaService
from core.router import (
    CONTINUE_COMPLETE_MESSAGE,
    MEMORY_HONESTY_MESSAGE,
    REALTIME_REFUSAL_MESSAGE,
    is_bare_continue_query,
    is_memory_persistence_query,
    is_realtime_query,
    match_imperative_doc_read,
    match_pure_doc_append,
    route_query,
)
from core.tools import ToolManager
from mcp_client import MCPClient

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise AI assistant running on the user's own computer with no internet access. "
    "Answer directly using your knowledge and the conversation context. "
    "You have no persistent memory across sessions: you only see the current session's conversation and cannot store, save, or recall anything between sessions. "
    "Never invent real-time facts, personal details, or document contents."
)

TOOL_SYSTEM_SUFFIX = (
    "Tool and knowledge-base rules:\n"
    "- Use read_doc_contents or edit_document only for named documents not already provided in context.\n"
    "- For document questions, use ONLY the returned document text and do not add or invent outside details.\n"
    "- Use search_knowledge_base for facts from the loaded knowledge base (prefer top_k=3).\n"
    "- For knowledge-base answers: use only retrieved chunks, separate document facts from general background, "
    "never invent numbers, and state explicitly which values are missing if a calculation lacks inputs. "
    "If chunks are exam questions or lists without a worked solution, say your knowledge base contains practice questions on the topic but no worked solution (do not call them examples). "
    "If no relevant results are found, answer in one sentence without offering extra help.\n"
    "- Answer general parts of a question directly without mentioning the knowledge base."
)

TOOL_SYSTEM_PROMPT = f"{DEFAULT_SYSTEM_PROMPT}\n\n{TOOL_SYSTEM_SUFFIX}"


CONCISE_SUFFIX = (
    "Keep your final answer concise (around 150 words or fewer) and always finish sentences cleanly."
)
TRUNCATION_NOTE = "[Note: answer cut at the length limit; ask me to continue.]"

KB_TOOL_NAMES = frozenset({"search_knowledge_base"})
DOC_TOOL_NAMES = frozenset({"read_doc_contents", "edit_document"})


class Chat:
    MAX_TOOL_ITERATIONS = 10
    MAX_HISTORY_MESSAGES = 20
    MAX_HISTORY_TOKENS = 1400
    DEFAULT_NUM_PREDICT = 256

    def __init__(
        self,
        llm_service: OllamaService,
        clients: dict[str, MCPClient],
        system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = MAX_TOOL_ITERATIONS,
        request_timeout: Optional[float] = None,
        max_history_messages: int = MAX_HISTORY_MESSAGES,
        max_history_tokens: Optional[int] = None,
        concise_answers: Optional[bool] = None,
        num_predict: Optional[int] = None,
    ):
        self.llm_service: OllamaService = llm_service
        self.clients: dict[str, MCPClient] = clients
        self.system_prompt: Optional[str] = system_prompt
        self.max_iterations: int = max_iterations
        self.max_history_messages: int = max_history_messages
        self.max_history_tokens: int = (
            max_history_tokens
            if max_history_tokens is not None
            else int(os.getenv("OLLAMA_MAX_HISTORY_TOKENS", str(self.MAX_HISTORY_TOKENS)))
        )
        if concise_answers is not None:
            self.concise_answers: bool = concise_answers
        else:
            self.concise_answers = os.getenv("CONCISE_ANSWERS", "1").strip().lower() not in {"0", "false", "no", "off"}

        if num_predict is not None:
            self.num_predict: Optional[int] = num_predict if num_predict > 0 else None
        elif not self.concise_answers:
            self.num_predict = None
        else:
            env_np = int(os.getenv("OLLAMA_NUM_PREDICT", str(self.DEFAULT_NUM_PREDICT)))
            self.num_predict = env_np if env_np > 0 else None
        if request_timeout is not None:
            self.request_timeout: float = request_timeout
        else:
            self.request_timeout = float(os.getenv("OLLAMA_TIMEOUT", "180"))
        self.inactivity_timeout: float = float(
            os.getenv("OLLAMA_INACTIVITY_TIMEOUT", "60")
        )
        self.messages: list = []
        self._active_request_id: Optional[str] = None
        self._last_reply_truncated: bool = False
        self.last_turn_metrics: dict[str, Any] = {}
        self.last_turn_tool_messages: list[dict[str, str]] = []

    @staticmethod
    def _filter_tools_for_route(tools: list[dict[str, Any]], route: Any) -> list[dict[str, Any]]:
        """Scope attached MCP tools to match the router decision (KB vs doc vs mixed)."""
        if not tools or not getattr(route, "attach_tools", False):
            return []
        use_kb = getattr(route, "use_kb_tools", False)
        use_doc = getattr(route, "use_doc_tools", False)
        if use_kb and use_doc:
            return tools
        allowed: set[str] = set()
        if use_kb:
            allowed.update(KB_TOOL_NAMES)
        if use_doc:
            allowed.update(DOC_TOOL_NAMES)
        return [t for t in tools if t.get("function", {}).get("name") in allowed]

    @staticmethod
    def _estimate_message_tokens(msg: dict[str, Any]) -> int:
        content = msg.get("content") or ""
        return max(1, len(str(content)) // 4) + 4

    def _trim_history(self) -> None:
        """Keep recent turns within message and token budgets, always keeping the newest user message."""
        if not self.messages:
            return

        if self.max_history_messages > 0 and len(self.messages) > self.max_history_messages:
            trimmed = self.messages[-self.max_history_messages :]
            user_idx = next((i for i, m in enumerate(trimmed) if m.get("role") == "user"), None)
            self.messages = trimmed[user_idx:] if user_idx is not None else trimmed

        if self.max_history_tokens > 0:
            # Drop oldest whole turns (starting at user boundaries) until within token budget,
            # never dropping the newest user message (or final turn).
            while (
                len(self.messages) > 2
                and sum(self._estimate_message_tokens(m) for m in self.messages) > self.max_history_tokens
            ):
                next_user = next(
                    (i for i in range(1, len(self.messages)) if self.messages[i].get("role") == "user"),
                    None,
                )
                if next_user is None:
                    break
                self.messages = self.messages[next_user:]

    async def _process_query(self, query: str):
        self.messages.append({"role": "user", "content": query})

    async def run(
        self,
        query: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> str:
        final_text_response = ""
        request_id = uuid.uuid4().hex[:8]
        self._active_request_id = request_id
        cancel_event = threading.Event()
        history_checkpoint = len(self.messages)
        self.last_turn_tool_messages = []

        turn_start = time.perf_counter()
        generations = 0
        tool_exec_s = 0.0
        tool_calls_count = 0
        llm_total_s = 0.0
        load_s = 0.0
        prompt_eval_s = 0.0
        prompt_eval_tokens = 0
        eval_s = 0.0
        eval_tokens = 0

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

            if not is_command and is_bare_continue_query(query) and not self._last_reply_truncated:
                self._last_reply_truncated = False
                self.messages = self.messages[:history_checkpoint] + [
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": CONTINUE_COMPLETE_MESSAGE},
                ]
                self._trim_history()
                total_s = time.perf_counter() - turn_start
                self.last_turn_metrics = {
                    "request_id": request_id,
                    "generations": 0,
                    "attach_tools": False,
                    "route_reason": "continue_complete_guard",
                    "tool_calls_count": 0,
                    "tool_exec_s": 0.0,
                    "llm_total_s": 0.0,
                    "load_s": 0.0,
                    "prompt_eval_s": 0.0,
                    "prompt_eval_tokens": 0,
                    "eval_s": 0.0,
                    "eval_tokens": 0,
                    "total_s": round(total_s, 3),
                }
                if os.getenv("DEBUG_LLM") in {"1", "2"}:
                    print(
                        f"[DEBUG_LLM] req={request_id} route attach_tools=False reason=continue_complete_guard\n"
                        f"[DEBUG_LLM] turn_summary req={request_id} generations=0 attach_tools=False "
                        f"tool_calls=0 tool_exec=0.00s llm=0.00s total={total_s:.2f}s"
                    )
                return CONTINUE_COMPLETE_MESSAGE

            if not is_command and is_realtime_query(query):
                self._last_reply_truncated = False
                self.messages = self.messages[:history_checkpoint] + [
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": REALTIME_REFUSAL_MESSAGE},
                ]
                self._trim_history()
                total_s = time.perf_counter() - turn_start
                self.last_turn_metrics = {
                    "request_id": request_id,
                    "generations": 0,
                    "attach_tools": False,
                    "route_reason": "realtime_guard",
                    "tool_calls_count": 0,
                    "tool_exec_s": 0.0,
                    "llm_total_s": 0.0,
                    "load_s": 0.0,
                    "prompt_eval_s": 0.0,
                    "prompt_eval_tokens": 0,
                    "eval_s": 0.0,
                    "eval_tokens": 0,
                    "total_s": round(total_s, 3),
                }
                if os.getenv("DEBUG_LLM") in {"1", "2"}:
                    print(
                        f"[DEBUG_LLM] req={request_id} route attach_tools=False reason=realtime_guard\n"
                        f"[DEBUG_LLM] turn_summary req={request_id} generations=0 attach_tools=False "
                        f"tool_calls=0 tool_exec=0.00s llm=0.00s total={total_s:.2f}s"
                    )
                return REALTIME_REFUSAL_MESSAGE

            if not is_command and is_memory_persistence_query(query):
                self._last_reply_truncated = False
                self.messages = self.messages[:history_checkpoint] + [
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": MEMORY_HONESTY_MESSAGE},
                ]
                self._trim_history()
                total_s = time.perf_counter() - turn_start
                self.last_turn_metrics = {
                    "request_id": request_id,
                    "generations": 0,
                    "attach_tools": False,
                    "route_reason": "memory_guard",
                    "tool_calls_count": 0,
                    "tool_exec_s": 0.0,
                    "llm_total_s": 0.0,
                    "load_s": 0.0,
                    "prompt_eval_s": 0.0,
                    "prompt_eval_tokens": 0,
                    "eval_s": 0.0,
                    "eval_tokens": 0,
                    "total_s": round(total_s, 3),
                }
                if os.getenv("DEBUG_LLM") in {"1", "2"}:
                    print(
                        f"[DEBUG_LLM] req={request_id} route attach_tools=False reason=memory_guard\n"
                        f"[DEBUG_LLM] turn_summary req={request_id} generations=0 attach_tools=False "
                        f"tool_calls=0 tool_exec=0.00s llm=0.00s total={total_s:.2f}s"
                    )
                return MEMORY_HONESTY_MESSAGE

            imperative_doc = match_imperative_doc_read(query)
            missing_docs: list[str] = list(getattr(self, "_last_missing_docs", []))
            if not is_command and imperative_doc and available_doc_ids:
                if not any(d.lower() == imperative_doc.lower() for d in available_doc_ids):
                    if imperative_doc not in missing_docs:
                        missing_docs.append(imperative_doc)

            if not is_command and missing_docs and available_doc_ids:
                self._last_reply_truncated = False
                missing_str = ", ".join(missing_docs)
                avail_str = ", ".join(available_doc_ids)
                noun = "Document" if len(missing_docs) == 1 else "Documents"
                verb = "was" if len(missing_docs) == 1 else "were"
                reply = f"{noun} {missing_str} {verb} not found. Available documents: {avail_str}"
                self.messages = self.messages[:history_checkpoint] + [
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": reply},
                ]
                self._trim_history()
                total_s = time.perf_counter() - turn_start
                self.last_turn_metrics = {
                    "request_id": request_id,
                    "generations": 0,
                    "attach_tools": False,
                    "route_reason": "missing_doc",
                    "tool_calls_count": 0,
                    "tool_exec_s": 0.0,
                    "llm_total_s": 0.0,
                    "load_s": 0.0,
                    "prompt_eval_s": 0.0,
                    "prompt_eval_tokens": 0,
                    "eval_s": 0.0,
                    "eval_tokens": 0,
                    "total_s": round(total_s, 3),
                }
                if os.getenv("DEBUG_LLM") in {"1", "2"}:
                    print(
                        f"[DEBUG_LLM] req={request_id} route attach_tools=False reason=missing_doc missing={missing_docs}\n"
                        f"[DEBUG_LLM] turn_summary req={request_id} generations=0 attach_tools=False "
                        f"tool_calls=0 tool_exec=0.00s llm=0.00s total={total_s:.2f}s"
                    )
                return reply

            if not is_command and imperative_doc and available_doc_ids:
                matched_id = next(
                    (d for d in available_doc_ids if d.lower() == imperative_doc.lower()),
                    None,
                )
                if matched_id:
                    self._last_reply_truncated = False
                    tool_t0 = time.perf_counter()
                    tool_msgs = await ToolManager.execute_tool_requests(
                        self.clients,
                        response=None,
                        tool_calls_override=[
                            {"function": {"name": "read_doc_contents", "arguments": {"doc_id": matched_id}}}
                        ],
                    )
                    tool_exec_s = time.perf_counter() - tool_t0
                    self.last_turn_tool_messages = list(tool_msgs)
                    raw_text = tool_msgs[0]["content"] if tool_msgs else ""
                    if len(raw_text) > 4000:
                        verbatim = f"{raw_text[:4000]}\n\n[truncated, {len(raw_text)} characters total]"
                    else:
                        verbatim = raw_text
                    self.messages = self.messages[:history_checkpoint] + [
                        {"role": "user", "content": query},
                        {"role": "assistant", "content": verbatim},
                    ]
                    self._trim_history()
                    total_s = time.perf_counter() - turn_start
                    self.last_turn_metrics = {
                        "request_id": request_id,
                        "generations": 0,
                        "attach_tools": False,
                        "route_reason": "verbatim_doc_read",
                        "tool_calls_count": 1,
                        "tool_exec_s": round(tool_exec_s, 3),
                        "llm_total_s": 0.0,
                        "load_s": 0.0,
                        "prompt_eval_s": 0.0,
                        "prompt_eval_tokens": 0,
                        "eval_s": 0.0,
                        "eval_tokens": 0,
                        "total_s": round(total_s, 3),
                    }
                    if os.getenv("DEBUG_LLM") in {"1", "2"}:
                        print(
                            f"[DEBUG_LLM] req={request_id} route attach_tools=False reason=verbatim_doc_read doc={matched_id}\n"
                            f"[DEBUG_LLM] turn_summary req={request_id} generations=0 attach_tools=False "
                            f"tool_calls=1 tool_exec={tool_exec_s:.2f}s llm=0.00s total={total_s:.2f}s"
                        )
                    return verbatim

            pure_append = match_pure_doc_append(query) if not is_command else None
            if pure_append and available_doc_ids:
                append_doc_raw, line_to_add = pure_append
                matched_append_id = next(
                    (d for d in available_doc_ids if d.lower() == append_doc_raw.lower()),
                    None,
                )
                if matched_append_id:
                    self._last_reply_truncated = False
                    tool_t0 = time.perf_counter()
                    read_msgs = await ToolManager.execute_tool_requests(
                        self.clients,
                        response=None,
                        tool_calls_override=[
                            {"function": {"name": "read_doc_contents", "arguments": {"doc_id": matched_append_id}}}
                        ],
                    )
                    current_text = read_msgs[0]["content"] if read_msgs else ""
                    new_text = f"{current_text}\n{line_to_add}" if current_text else line_to_add
                    edit_msgs = await ToolManager.execute_tool_requests(
                        self.clients,
                        response=None,
                        tool_calls_override=[
                            {
                                "function": {
                                    "name": "edit_document",
                                    "arguments": {
                                        "doc_id": matched_append_id,
                                        "old_str": current_text,
                                        "new_str": new_text,
                                    },
                                }
                            }
                        ],
                    )
                    tool_exec_s = time.perf_counter() - tool_t0
                    self.last_turn_tool_messages = list(read_msgs) + list(edit_msgs)
                    edit_content = edit_msgs[0]["content"] if edit_msgs else ""
                    if edit_content.startswith(("Tool error:", "Error:", "Error executing tool")):
                        reply = f"Edit failed: {edit_content}. The document was not changed."
                    else:
                        reply = f"Added the line to {matched_append_id}."
                    self.messages = self.messages[:history_checkpoint] + [
                        {"role": "user", "content": query},
                        {"role": "assistant", "content": reply},
                    ]
                    self._trim_history()
                    total_s = time.perf_counter() - turn_start
                    self.last_turn_metrics = {
                        "request_id": request_id,
                        "generations": 0,
                        "attach_tools": False,
                        "route_reason": "safe_doc_append",
                        "tool_calls_count": 2,
                        "tool_exec_s": round(tool_exec_s, 3),
                        "llm_total_s": 0.0,
                        "load_s": 0.0,
                        "prompt_eval_s": 0.0,
                        "prompt_eval_tokens": 0,
                        "eval_s": 0.0,
                        "eval_tokens": 0,
                        "total_s": round(total_s, 3),
                    }
                    if os.getenv("DEBUG_LLM") in {"1", "2"}:
                        print(
                            f"[DEBUG_LLM] req={request_id} route attach_tools=False reason=safe_doc_append doc={matched_append_id}\n"
                            f"[DEBUG_LLM] turn_summary req={request_id} generations=0 attach_tools=False "
                            f"tool_calls=2 tool_exec={tool_exec_s:.2f}s llm=0.00s total={total_s:.2f}s"
                        )
                    return reply

            route = route_query(
                query=query,
                available_doc_ids=available_doc_ids,
                injected_docs=injected_docs,
                is_command=is_command,
            )
            all_tools = await ToolManager.get_all_tools(self.clients) if route.attach_tools else []
            tools = self._filter_tools_for_route(all_tools, route)

            active_system_prompt = self.system_prompt
            if route.attach_tools and self.system_prompt == DEFAULT_SYSTEM_PROMPT:
                active_system_prompt = TOOL_SYSTEM_PROMPT
            if self.concise_answers and active_system_prompt and self.system_prompt == DEFAULT_SYSTEM_PROMPT:
                active_system_prompt = f"{active_system_prompt}\n\n{CONCISE_SUFFIX}"

            if os.getenv("DEBUG_LLM") in {"1", "2"}:
                print(
                    f"[DEBUG_LLM] req={request_id} route attach_tools={route.attach_tools} "
                    f"reason={route.reason} injected_docs={sorted(injected_docs)}"
                )

            effective_inactivity = min(self.inactivity_timeout, self.request_timeout)

            response = None
            last_edit_outcome: Optional[tuple[bool, str, str]] = None
            for iteration in range(1, self.max_iterations + 1):
                if os.getenv("DEBUG_LLM") in {"1", "2"}:
                    print(f"[DEBUG_LLM] req={request_id} chat iteration={iteration}/{self.max_iterations}")
                generations += 1
                gen_t0 = time.perf_counter()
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
                            num_predict=self.num_predict,
                            on_token=on_token,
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
                except ConnectionError:
                    cancel_event.set()
                    self.messages = self.messages[:history_checkpoint]
                    if os.getenv("DEBUG_LLM") == "1":
                        traceback.print_exc()
                    return (
                        "Error: Could not connect to local Ollama server. "
                        "Ensure Ollama is running (e.g., scripts\\start_ollama_gpu.ps1) and try again."
                    )
                except Exception as exc:
                    cancel_event.set()
                    self.messages = self.messages[:history_checkpoint]
                    if os.getenv("DEBUG_LLM") == "1":
                        traceback.print_exc()
                    msg = str(exc)
                    if "connect" in msg.lower() or "connection" in msg.lower():
                        return (
                            "Error: Could not connect to local Ollama server. "
                            "Ensure Ollama is running and try again."
                        )
                    return f"Error from model '{self.llm_service.model}': {msg}"

                llm_total_s += time.perf_counter() - gen_t0
                call_m = getattr(self.llm_service, "last_call_metrics", {}) or {}
                load_s += call_m.get("load_s", 0.0)
                prompt_eval_s += call_m.get("prompt_eval_s", 0.0)
                prompt_eval_tokens += call_m.get("prompt_eval_count", 0)
                eval_s += call_m.get("eval_s", 0.0)
                eval_tokens += call_m.get("eval_count", 0)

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

                    tool_calls_count += len(tool_calls)
                    tool_t0 = time.perf_counter()
                    tool_messages = await ToolManager.execute_tool_requests(
                        self.clients,
                        response,
                        tool_calls_override=tool_calls,
                        blocked_read_docs=injected_docs,
                    )
                    tool_exec_s += time.perf_counter() - tool_t0
                    if cancel_event.is_set() or self._active_request_id != request_id:
                        self.messages = self.messages[:history_checkpoint]
                        return ""
                    if os.getenv("DEBUG_LLM") == "2":
                        print(f"[DEBUG_LLM] tool_messages={tool_messages}")
                    self.last_turn_tool_messages.extend(tool_messages)
                    self.messages.extend(tool_messages)

                    for tc, tm in zip(tool_calls, tool_messages):
                        t_name, t_args = ToolManager._parse_tool_call(tc)
                        if t_name == "edit_document":
                            doc_id = str(t_args.get("doc_id") or "document")
                            tm_text = str(tm.get("content") or "")
                            if tm_text.startswith(("Tool error:", "Error:", "Error executing tool")):
                                reason = tm_text
                                for prefix in (
                                    "Tool error: ",
                                    "Invalid arguments for 'edit_document': ",
                                    "Error executing tool 'edit_document': ",
                                    "Error: ",
                                ):
                                    if reason.startswith(prefix):
                                        reason = reason[len(prefix) :]
                                reason = reason.strip().rstrip(".")
                                last_edit_outcome = (False, doc_id, reason)
                            else:
                                last_edit_outcome = (True, doc_id, "")

                    not_found_msg = None
                    for tm in tool_messages:
                        if tm.get("tool_name") == "search_knowledge_base":
                            try:
                                parsed_tm = json.loads(tm.get("content", ""))
                                if isinstance(parsed_tm, dict) and parsed_tm.get("not_found") and parsed_tm.get("message"):
                                    not_found_msg = str(parsed_tm["message"])
                                    break
                            except Exception:
                                pass
                    if not_found_msg:
                        self._last_reply_truncated = False
                        final_text_response = not_found_msg
                        break
                    continue

                final_text_response = self.llm_service.text_from_message(response)
                hit_num_predict = (
                    self.num_predict is not None
                    and self.num_predict > 0
                    and int(call_m.get("eval_count") or 0) >= self.num_predict
                )
                is_truncated = (
                    call_m.get("done_reason") == "length" or hit_num_predict
                ) and bool(final_text_response)
                self._last_reply_truncated = is_truncated
                if is_truncated:
                    final_text_response = f"{final_text_response.rstrip()}\n\n{TRUNCATION_NOTE}"
                break
            else:
                self._last_reply_truncated = False
                final_text_response = (
                    f"Stopped after reaching the maximum of {self.max_iterations} "
                    "tool-calling iterations without a final response."
                )

            if os.getenv("DEBUG_LLM") == "1" and self.last_turn_tool_messages:
                kb_texts = [
                    m.get("content", "")
                    for m in self.last_turn_tool_messages
                    if m.get("tool_name") == "search_knowledge_base"
                ]
                if kb_texts:
                    ungrounded = find_ungrounded_numbers(final_text_response, kb_texts, query)
                    if ungrounded:
                        print(f"[DEBUG_LLM] warning: ungrounded numbers in KB answer: {ungrounded}")

            if last_edit_outcome is not None:
                edit_ok, edit_doc_id, edit_reason = last_edit_outcome
                if not edit_ok:
                    self._last_reply_truncated = False
                    final_text_response = f"Edit failed: {edit_reason}. The document was not changed."
                elif edit_doc_id and edit_doc_id.lower() not in (final_text_response or "").lower():
                    prefix = f"Confirmed edit to {edit_doc_id}."
                    final_text_response = f"{prefix} {final_text_response}".strip() if final_text_response else prefix

            if chunks_look_like_question_list(self.last_turn_tool_messages) and final_text_response:
                final_text_response = f"{final_text_response.rstrip()}\n\n{PRACTICE_QUESTIONS_NOTE}"

            history_assistant_text = final_text_response
            sources_line = format_kb_sources(self.last_turn_tool_messages)
            if sources_line and final_text_response:
                final_text_response = f"{final_text_response.rstrip()}\n\n{sources_line}"

            # Compact finished turn: keep only clean user query and final assistant text in history,
            # dropping intermediate tool_calls, tool results, @file <context> wrappers, and Sources line.
            self.messages = self.messages[:history_checkpoint] + [
                {"role": "user", "content": query},
                {"role": "assistant", "content": history_assistant_text},
            ]
            self._trim_history()

            total_s = time.perf_counter() - turn_start
            self.last_turn_metrics = {
                "request_id": request_id,
                "generations": generations,
                "attach_tools": route.attach_tools,
                "route_reason": route.reason,
                "tool_calls_count": tool_calls_count,
                "tool_exec_s": round(tool_exec_s, 3),
                "llm_total_s": round(llm_total_s, 3),
                "load_s": round(load_s, 3),
                "prompt_eval_s": round(prompt_eval_s, 3),
                "prompt_eval_tokens": prompt_eval_tokens,
                "eval_s": round(eval_s, 3),
                "eval_tokens": eval_tokens,
                "truncated": bool(self._last_reply_truncated),
                "total_s": round(total_s, 3),
            }
            if os.getenv("DEBUG_LLM") in {"1", "2"}:
                print(
                    f"[DEBUG_LLM] turn_summary req={request_id} generations={generations} "
                    f"attach_tools={route.attach_tools} tool_calls={tool_calls_count} "
                    f"tool_exec={tool_exec_s:.2f}s llm={llm_total_s:.2f}s "
                    f"(load={load_s:.2f}s prompt_eval={prompt_eval_s:.2f}s/{prompt_eval_tokens}tok "
                    f"eval={eval_s:.2f}s/{eval_tokens}tok) total={total_s:.2f}s"
                )

            return final_text_response
        except (asyncio.CancelledError, KeyboardInterrupt):
            cancel_event.set()
            self.messages = self.messages[:history_checkpoint]
            raise