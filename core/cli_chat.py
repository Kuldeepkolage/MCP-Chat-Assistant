import os
from typing import List, Optional, Tuple
from mcp.types import Prompt, PromptMessage, TextContent

from core.chat import Chat
from core.ollama_service import OllamaService
from mcp_client import MCPClient


class CliChat(Chat):
    def __init__(
        self,
        doc_client: MCPClient,
        clients: dict[str, MCPClient],
        llm_service: OllamaService,
        concise_answers: Optional[bool] = None,
        num_predict: Optional[int] = None,
    ):
        super().__init__(
            clients=clients,
            llm_service=llm_service,
            concise_answers=concise_answers,
            num_predict=num_predict,
        )

        self.doc_client: MCPClient = doc_client
        self._last_injected_docs: set[str] = set()
        self._last_missing_docs: list[str] = []
        self._last_was_command: bool = False

    async def list_prompts(self) -> list[Prompt]:
        return await self.doc_client.list_prompts()

    async def list_docs_ids(self) -> list[str]:
        return await self.doc_client.read_resource("docs://documents")

    async def get_doc_content(self, doc_id: str) -> str:
        return await self.doc_client.read_resource(f"docs://documents/{doc_id}")

    async def get_prompt(
        self, command: str, doc_id: str
    ) -> list[PromptMessage]:
        return await self.doc_client.get_prompt(command, {"doc_id": doc_id})

    async def _extract_resources(self, query: str) -> str:
        raw_mentions = [word[1:].rstrip(".,?!:;)") for word in query.split() if word.startswith("@")]
        mentions = [m for m in raw_mentions if m]
        if not mentions:
            self._last_injected_docs = set()
            self._last_missing_docs = []
            return ""

        try:
            doc_ids = await self.list_docs_ids()
        except Exception:
            self._last_injected_docs = set()
            self._last_missing_docs = []
            return ""

        doc_by_lower = {d.lower(): d for d in doc_ids}
        self._last_missing_docs = [m for m in mentions if m.lower() not in doc_by_lower]

        mentioned_docs: list[Tuple[str, str]] = []
        for doc_id in doc_ids:
            if doc_id.lower() in {m.lower() for m in mentions}:
                try:
                    content = await self.get_doc_content(doc_id)
                    mentioned_docs.append((doc_id, content))
                except Exception:
                    continue

        self._last_injected_docs = {doc_id.lower() for doc_id, _ in mentioned_docs}

        return "".join(
            f'\n<document id="{doc_id}">\n{content}\n</document>\n'
            for doc_id, content in mentioned_docs
        )

    async def run(self, query: str) -> str:
        stripped = query.strip()
        if stripped.startswith("/"):
            words = stripped.split()
            command = words[0].lstrip("/")
            if not command:
                return "Please enter a command name (e.g., /format deposition.md)."
            if len(words) < 2:
                return f"Missing document ID. Usage: /{command} <doc_id> (e.g., /{command} deposition.md)"
        try:
            return await super().run(query)
        except ValueError as exc:
            return str(exc)

    async def _process_command(self, query: str) -> bool:
        stripped = query.strip()
        if not stripped.startswith("/"):
            return False

        words = stripped.split()
        command = words[0].lstrip("/")
        if not command or len(words) < 2:
            raise ValueError(
                f"Missing document ID. Usage: /{command or '<command>'} <doc_id> (e.g., /format deposition.md)"
            )

        messages = await self.doc_client.get_prompt(
            command, {"doc_id": words[1]}
        )

        self.messages += convert_prompt_messages_to_message_params(messages)
        return True

    async def _process_query(self, query: str):
        self._last_injected_docs = set()
        self._last_missing_docs = []
        self._last_was_command = False
        if await self._process_command(query):
            self._last_was_command = True
            return

        added_resources = await self._extract_resources(query)
        if not added_resources.strip():
            self.messages.append({"role": "user", "content": query})
            return

        prompt = f"""
        The user has a question:
        <query>
        {query}
        </query>

        The following context contains the full referenced document(s):
        <context>
        {added_resources}
        </context>

        Answer concisely and directly from the provided document content.
        """

        self.messages.append({"role": "user", "content": prompt})


def convert_prompt_message_to_message_param(prompt_message: PromptMessage) -> dict:
    role = "user" if prompt_message.role == "user" else "assistant"

    content = prompt_message.content

    if isinstance(content, TextContent):
        return {"role": role, "content": content.text}

    if isinstance(content, dict):
        if content.get("type") == "text":
            return {"role": role, "content": content.get("text", "")}

    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, TextContent):
                texts.append(item.text)
            elif isinstance(item, dict) and item.get("type") == "text":
                texts.append(item.get("text", ""))
        return {"role": role, "content": "\n".join(texts)}

    return {"role": role, "content": ""}


def convert_prompt_messages_to_message_params(
    prompt_messages: List[PromptMessage],
) -> List[dict]:
    return [
        convert_prompt_message_to_message_param(msg) for msg in prompt_messages
    ]


def build_cli_chat(
    doc_client: MCPClient,
    clients: dict[str, MCPClient],
    llm_service: Optional[OllamaService] = None,
    model: Optional[str] = None,
    concise_answers: Optional[bool] = None,
    num_predict: Optional[int] = None,
) -> CliChat:
    """Shared factory for main.py and scripts/live_smoke.py so wiring cannot drift."""
    service = llm_service or OllamaService(model=model or os.getenv("OLLAMA_MODEL", "llama3.1"))
    return CliChat(
        doc_client=doc_client,
        clients=clients,
        llm_service=service,
        concise_answers=concise_answers,
        num_predict=num_predict,
    )