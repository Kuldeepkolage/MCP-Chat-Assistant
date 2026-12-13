import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

_KB_INTENT_PATTERNS = (
    re.compile(r"\bknowledge\s*base\b", re.IGNORECASE),
    re.compile(r"\bquestion\s*bank\b", re.IGNORECASE),
    re.compile(
        r"\b(?:my|the|loaded|uploaded)\s+(?:study\s+|reference\s+|project\s+)?(?:docs|documents|files|notes|pdfs|resume|brief)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\baccording\s+to\s+(?:my|the)\s+(?:docs?|documents?|files?|notes?|pdfs?|resume|knowledge\s*base)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:search|check|look\s+up|find)\s+(?:in\s+)?(?:my|the)\s+(?:study\s+|reference\s+)?(?:docs?|documents?|files?|notes?|pdfs?|resume|knowledge\s*base)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bdata/docs\b", re.IGNORECASE),
)

_DOC_ACTION_RE = re.compile(
    r"\b(?:read|open|show|view|fetch|print|edit|update|modify|replace|change|rewrite|format|summarize)\b",
    re.IGNORECASE,
)
_FILENAME_RE = re.compile(r"\b[\w.-]+\.(?:md|txt|pdf|docx)\b", re.IGNORECASE)
_AT_MENTION_RE = re.compile(r"@([\w.-]+)")


@dataclass(frozen=True)
class RouteDecision:
    """Deterministic pre-model routing decision."""

    attach_tools: bool
    use_kb_tools: bool
    use_doc_tools: bool
    reason: str


def route_query(
    query: str,
    available_doc_ids: Optional[Iterable[str]] = None,
    injected_docs: Optional[Iterable[str]] = None,
    is_command: bool = False,
) -> RouteDecision:
    """Decide whether to attach MCP tools before calling the LLM."""
    if is_command:
        return RouteDecision(
            attach_tools=True,
            use_kb_tools=False,
            use_doc_tools=True,
            reason="slash_command",
        )

    text = (query or "").strip()
    if not text:
        return RouteDecision(
            attach_tools=False,
            use_kb_tools=False,
            use_doc_tools=False,
            reason="empty_query",
        )

    injected_set = {d.lower() for d in (injected_docs or ())}
    available_set = {d.lower() for d in (available_doc_ids or ())}

    has_kb_intent = any(pat.search(text) for pat in _KB_INTENT_PATTERNS)

    # Check explicit document references not already satisfied by @file injection.
    mentioned_files = {m.lower() for m in _FILENAME_RE.findall(text)}
    at_mentions = {m.lower() for m in _AT_MENTION_RE.findall(text)}
    non_injected_files = (mentioned_files | (at_mentions & available_set)) - injected_set

    has_doc_action = bool(_DOC_ACTION_RE.search(text))
    # Also match stem names of available_doc_ids (e.g. "summarize the deposition" -> deposition.md)
    non_injected_stems = {
        Path(d).stem.lower()
        for d in available_set
        if d not in injected_set and len(Path(d).stem) >= 4
    }
    mentions_doc_stem = any(
        re.search(rf"\b{re.escape(stem)}\b", text, re.IGNORECASE)
        for stem in non_injected_stems
    )

    # Any non-injected known/named file with or without explicit verb, or explicit doc action
    # targeting a document/file/stem when not already injected.
    has_doc_intent = bool(non_injected_files) or (
        has_doc_action
        and (
            mentions_doc_stem
            or (
                bool(re.search(r"\b(?:document|doc|file)\b", text, re.IGNORECASE))
                and not injected_set
            )
        )
    )

    # If the user explicitly asks to edit an injected @file, allow doc tools (edit_document)
    if injected_set and re.search(r"\b(?:edit|update|modify|replace|change|rewrite)\b", text, re.IGNORECASE):
        has_doc_intent = True

    if not has_kb_intent and not has_doc_intent:
        reason = "injected_at_file_only" if injected_set else "direct_no_tools"
        return RouteDecision(
            attach_tools=False,
            use_kb_tools=False,
            use_doc_tools=False,
            reason=reason,
        )

    return RouteDecision(
        attach_tools=True,
        use_kb_tools=has_kb_intent,
        use_doc_tools=has_doc_intent,
        reason="kb_and_doc_intent" if (has_kb_intent and has_doc_intent) else (
            "kb_intent" if has_kb_intent else "doc_intent"
        ),
    )
