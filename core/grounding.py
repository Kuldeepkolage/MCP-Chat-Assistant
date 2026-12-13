import ast
import operator
from typing import Any, Optional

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
