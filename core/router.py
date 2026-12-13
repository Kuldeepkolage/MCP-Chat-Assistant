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


REALTIME_REFUSAL_MESSAGE = (
    "I run on your computer without internet access and cannot check real-time or live information "
    "(such as current weather, news, prices, scores, traffic, exchange rates, or the current time/date)."
)

_EXPLANATORY_PREFIX_RE = re.compile(
    r"^\s*(?:explain\s+how|explain\s+what|how\s+(?:does|do)|what\s+is\s+(?:a|an)\s+|"
    r"what\s+are\s+|history\s+of|define\s+|why\s+(?:does|do|is)\s+)",
    re.IGNORECASE,
)

_REALTIME_PATTERNS = (
    re.compile(r"\b(?:how\s+is|what(?:'s|\s+is))(?:\s+the)?\s+weather\b", re.IGNORECASE),
    re.compile(r"\bweather\s+(?:now|today|tonight|tomorrow|currently|forecast|in\s+[a-zA-Z]+)\b", re.IGNORECASE),
    re.compile(r"\b(?:current|today'?s|latest|live|breaking)\s+(?:weather|news|headlines|traffic|score|scores)\b", re.IGNORECASE),
    re.compile(r"\b(?:stock|share|crypto|bitcoin|btc|eth)\s+price(?:s)?\b", re.IGNORECASE),
    re.compile(r"\bprice\s+of\s+(?:apple|tesla|bitcoin|gold|oil)\b", re.IGNORECASE),
    re.compile(r"\b(?:live|current|today'?s)\s+(?:exchange\s+rate|currency\s+rate)\b", re.IGNORECASE),
    re.compile(r"\bexchange\s+rate\s+(?:today|now|currently|between)\b", re.IGNORECASE),
    re.compile(r"\b(?:what\s+time\s+is\s+it|current\s+time|current\s+date|what\s+is\s+today'?s\s+date)\b", re.IGNORECASE),
    re.compile(r"\b(?:who\s+won\s+(?:today|tonight|last\s+night)|sports\s+scores?\s+(?:today|now|live))\b", re.IGNORECASE),
    re.compile(r"\btraffic\s+(?:now|today|currently|conditions|on\s+the)\b", re.IGNORECASE),
)


def is_realtime_query(query: str) -> bool:
    """Return True if query asks for live/current real-time conditions rather than general explanations."""
    text = (query or "").strip()
    if not text:
        return False
    # Never block explicit knowledge-base or document queries
    if any(pat.search(text) for pat in _KB_INTENT_PATTERNS):
        return False
    if _EXPLANATORY_PREFIX_RE.search(text):
        return False
    return any(pat.search(text) for pat in _REALTIME_PATTERNS)


MEMORY_HONESTY_MESSAGE = (
    "I have no persistent memory across sessions and cannot store, save, or recall information "
    "after this session ends. I can only see the messages in our current conversation."
)

_MEMORY_EXPLANATORY_RE = re.compile(
    r"(?:\b(?:ram|rom|cache|virtual|heap|stack|flash|computer|shared)\s+memory\b|"
    r"\bmemory\s+(?:management|leak|allocation|hierarchy|model|card|addressing|bandwidth)\b|"
    r"\bdifference\s+between\b)",
    re.IGNORECASE,
)

_MEMORY_PERSISTENCE_PATTERNS = (
    re.compile(
        r"\b(?:remember|store|save|keep|record|memorize)\b.*\b(?:memory|across\s+sessions?|next\s+time|next\s+session|for\s+later|permanently|forever)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:in|into|to)\s+your\s+(?:long[- ]term\s+|persistent\s+)?memory\b", re.IGNORECASE),
    re.compile(
        r"\b(?:don'?t|do\s+not)\s+forget\b.*\b(?:next\s+time|next\s+session|later|after\s+this)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bremember\s+(?:that\s+)?my\s+(?:name|email|age|birthday|address|phone|preference|favorite)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:what\s+did\s+i\s+(?:tell|say\s+to)\s+you|do\s+you\s+remember\s+(?:me|what\s+i\s+(?:told|said)))\b.*\b(?:last\s+time|yesterday|last\s+session|last\s+week|earlier\s+session|previously)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+did\s+we\s+(?:talk\s+about|discuss)\s+(?:yesterday|last\s+time|last\s+session|last\s+week)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdo\s+you\s+(?:have|keep)\s+(?:a\s+)?(?:persistent|long[- ]term)\s+memory\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcan\s+you\s+(?:remember|store|save)\b.*\b(?:between\s+sessions|across\s+sessions|next\s+session|permanently)\b",
        re.IGNORECASE,
    ),
)


def is_memory_persistence_query(query: str) -> bool:
    """Return True if query asks to store/recall across sessions rather than asking about memory concepts."""
    text = (query or "").strip()
    if not text:
        return False
    if any(pat.search(text) for pat in _KB_INTENT_PATTERNS):
        return False
    if _EXPLANATORY_PREFIX_RE.search(text) or _MEMORY_EXPLANATORY_RE.search(text):
        return False
    return any(pat.search(text) for pat in _MEMORY_PERSISTENCE_PATTERNS)


CONTINUE_COMPLETE_MESSAGE = "My last answer was complete. Tell me what you want more detail on."

_BARE_CONTINUE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:continue|go\s+on|keep\s+going|more|go\s+ahead|carry\s+on|tell\s+me\s+more)(?:\s+please)?\s*[.?!]?\s*$",
    re.IGNORECASE,
)


def is_bare_continue_query(query: str) -> bool:
    """Return True ONLY when the whole message is a bare continuation request with no new content."""
    return bool(_BARE_CONTINUE_RE.match((query or "").strip()))


_IMPERATIVE_READ_RE = re.compile(
    r"^\s*(?:(?:please|kindly)\s+)?(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?"
    r"(?:read|show(?:\s+me)?|open|print|display)\s+"
    r"(?:the\s+(?:file|doc|document)\s+)?@?([\w.-]+\.(?:md|txt|pdf|docx))\s*(?:please)?\s*[.?!]?\s*$",
    re.IGNORECASE,
)

_COMPOUND_EDIT_VERB_RE = re.compile(
    r"\b(?:add|append|insert|write|change|replace|delete|remove|update|edit|rename)\b",
    re.IGNORECASE,
)
_COMPOUND_SEQUENCE_RE = re.compile(
    r"(?:;|\b(?:and\s+then|then|after\s+that|next|also)\b)",
    re.IGNORECASE,
)


def match_imperative_doc_read(query: str) -> Optional[str]:
    """Return the document filename ONLY if the whole message is a single pure read/show/open/print/display command."""
    text = (query or "").strip()
    if not text:
        return None
    if _COMPOUND_EDIT_VERB_RE.search(text) or _COMPOUND_SEQUENCE_RE.search(text):
        return None
    if len(_FILENAME_RE.findall(text)) > 1 or len(_AT_MENTION_RE.findall(text)) > 1:
        return None
    m = _IMPERATIVE_READ_RE.match(text)
    return m.group(1) if m else None


_PURE_APPEND_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:add|append|insert)\s+"
    r"(?:(?:the|a)\s+(?:line|text)\s+)?"
    r"(?:\"([^\"]+)\"|'([^']+)')\s+"
    r"(?:to|in|into)\s+(?:the\s+(?:file|doc|document)\s+)?@?([\w.-]+\.(?:md|txt|pdf|docx))\s*[.?!]?\s*$",
    re.IGNORECASE,
)
_NON_APPEND_EDIT_VERB_RE = re.compile(
    r"\b(?:change|replace|delete|remove|update|edit|rename|rewrite|read|show|open|print|display|summarize)\b",
    re.IGNORECASE,
)


def match_pure_doc_append(query: str) -> Optional[tuple[str, str]]:
    """Return (doc_id, text_to_add) ONLY if the whole message is a pure quoted add/append/insert to one doc."""
    text = (query or "").strip()
    if not text:
        return None
    if _COMPOUND_SEQUENCE_RE.search(text) or _NON_APPEND_EDIT_VERB_RE.search(text):
        return None
    if len(_FILENAME_RE.findall(text)) > 1 or len(_AT_MENTION_RE.findall(text)) > 1:
        return None
    m = _PURE_APPEND_RE.match(text)
    if not m:
        return None
    quoted = m.group(1) if m.group(1) is not None else m.group(2)
    doc_id = m.group(3)
    if not quoted or not quoted.strip():
        return None
    return doc_id, quoted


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
