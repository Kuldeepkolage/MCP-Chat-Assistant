import ast
import json
import operator
import re
from typing import Any, Iterable, Optional

NO_RESULTS_MESSAGE = (
    "No relevant results found in the knowledge base. "
    "Reply in one sentence that the loaded documents do not contain an answer to this question, "
    "do not invent facts or numbers, and do not offer extra help."
)

GROUNDING_NOTE = (
    "Grounding rules: Answer using only the retrieved document chunks above. "
    "Clearly separate document facts from any general background. "
    "If the retrieved chunks are exam questions, question banks, or topic lists without a worked solution, "
    "state explicitly that your knowledge base contains practice questions on the topic but no worked solution, "
    "and do not call them examples. "
    "Never invent numeric values; if a calculation lacks required numbers in the document, "
    "state explicitly which values are missing."
)

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_arithmetic(expr: str) -> float:
    """Safely evaluate a basic arithmetic expression via AST (no arbitrary code execution)."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError("Division by zero")
            return _BIN_OPS[type(node.op)](left, right)
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    return _eval(tree)


def bayes_ppv(
    prevalence: float,
    sensitivity: float,
    false_positive_rate: Optional[float] = None,
    specificity: Optional[float] = None,
) -> dict[str, Any]:
    """Deterministically compute P(Disease | Positive) or report missing inputs."""
    missing: list[str] = []
    if prevalence is None:
        missing.append("prevalence")
    if sensitivity is None:
        missing.append("sensitivity")

    fpr = false_positive_rate
    if fpr is None and specificity is not None:
        fpr = 1.0 - specificity
    if fpr is None:
        missing.append("false_positive_rate (or specificity)")

    if missing:
        return {"computable": False, "missing": missing, "ppv": None}

    p_pos = sensitivity * prevalence + fpr * (1.0 - prevalence)
    if p_pos == 0:
        return {"computable": False, "missing": ["non-zero P(+)"], "ppv": None}

    ppv = (sensitivity * prevalence) / p_pos
    return {"computable": True, "missing": [], "ppv": ppv, "p_positive": p_pos}


_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])\d[\d,]*(?:\.\d+)?%?(?![A-Za-z0-9_]|\.\d)")


def _extract_normalized_numbers(text: str) -> list[str]:
    nums: list[str] = []
    for raw in _NUM_RE.findall(text or ""):
        norm = raw.replace(",", "").rstrip("%")
        if norm:
            nums.append(norm)
    return nums


def find_ungrounded_numbers(
    answer: str,
    retrieved_texts: Iterable[str],
    question: str = "",
) -> list[str]:
    """Return numbers appearing in answer that are absent from retrieved_texts and question."""
    allowed: set[str] = set(_extract_normalized_numbers(question))
    for txt in retrieved_texts:
        allowed.update(_extract_normalized_numbers(txt))

    ungrounded: list[str] = []
    seen: set[str] = set()
    for num in _extract_normalized_numbers(answer):
        if num not in allowed and num not in seen:
            seen.add(num)
            ungrounded.append(num)
    return ungrounded


PRACTICE_QUESTIONS_NOTE = (
    "Note: the retrieved passages are practice questions; "
    "your knowledge base has no worked solution for this."
)

_QUESTION_NUM_RE = re.compile(
    r"(?:^|\n|\s)(?:Q\.?\s*\d+|\d+\s+[A-Z]|\d+[.)]|\(?[ivx]+\)|[a-e]\))",
    re.MULTILINE,
)
_IMPERATIVE_STEM_RE = re.compile(
    r"\b(?:find|explain|justify|calculate|list|discuss|compare|derive|illustrate|"
    r"elaborate|define|state|describe|write|what|which|how|use\s+baye)\b",
    re.IGNORECASE,
)
_SOLUTION_MARKER_RE = re.compile(
    r"\b(?:worked\s+solution|worked\s+example|solution\s*:|answer\s*:|proof\s*:|step\s+1\s*:)\b",
    re.IGNORECASE,
)


def chunks_look_like_question_list(tool_messages: Iterable[dict[str, Any]]) -> bool:
    """Return True when all retrieved KB chunks look like exam/practice questions with no worked solution."""
    texts: list[str] = []
    for msg in tool_messages:
        if msg.get("tool_name") != "search_knowledge_base":
            continue
        raw = (msg.get("content") or "").strip()
        if not raw or raw == NO_RESULTS_MESSAGE or not raw.startswith("["):
            continue
        try:
            items = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                    texts.append(item["text"])

    if not texts:
        return False

    for txt in texts:
        if _SOLUTION_MARKER_RE.search(txt):
            return False
        has_q_marker = bool(_QUESTION_NUM_RE.search(txt)) or ("?" in txt) or ("question bank" in txt.lower())
        has_stem = bool(_IMPERATIVE_STEM_RE.search(txt))
        if not (has_q_marker and has_stem):
            return False
    return True


def format_kb_sources(tool_messages: Iterable[dict[str, Any]]) -> str:
    """Build a deterministic 'Sources: <file> (chunk n)' or '(chunks a, b)' line, merged per file."""
    chunks_by_source: dict[str, list[int]] = {}
    seen_order: list[str] = []

    for msg in tool_messages:
        if msg.get("tool_name") != "search_knowledge_base":
            continue
        raw = (msg.get("content") or "").strip()
        if not raw or raw == NO_RESULTS_MESSAGE or not raw.startswith("["):
            continue
        try:
            items = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            source = item.get("source")
            if not source:
                continue
            src = str(source)
            if src not in chunks_by_source:
                chunks_by_source[src] = []
                seen_order.append(src)
            chunk_idx = item.get("chunk_index")
            if isinstance(chunk_idx, int) and chunk_idx not in chunks_by_source[src]:
                chunks_by_source[src].append(chunk_idx)

    if not seen_order:
        return ""

    entries: list[str] = []
    for src in seen_order:
        idxs = chunks_by_source[src]
        if len(idxs) == 1:
            entries.append(f"{src} (chunk {idxs[0]})")
        elif len(idxs) > 1:
            joined = ", ".join(str(i) for i in idxs)
            entries.append(f"{src} (chunks {joined})")
        else:
            entries.append(src)
    return "Sources: " + ", ".join(entries)
