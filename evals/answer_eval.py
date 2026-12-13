import os
from pathlib import Path
from typing import Any, Optional

from core.grounding import find_ungrounded_numbers
from core.ollama_service import OllamaService
from evals.retrieval_eval import build_bm25_retriever, load_golden_dataset
from rag.retriever import Retriever

RAG_SYSTEM_PROMPT = (
    "You are a grounded QA assistant. Answer the user's question using ONLY the "
    "provided document chunks. Always cite the exact source filename(s) you used "
    "(for example: Source: filename.pdf). If the provided chunks do not contain "
    'the answer, reply: "Not in the documents." Do not invent facts.'
)

NOT_FOUND_PHRASES = (
    "not in the documents",
    "not found in the documents",
    "not mentioned in the",
    "cannot find",
    "can't find",
    "no information",
    "not provided in the",
    "does not contain",
)


def check_keywords(answer: str, expected_keywords: list[str]) -> tuple[bool, float, list[str]]:
    """Return (all_matched, recall_ratio, missing_keywords) case-insensitively."""
    if not expected_keywords:
        return True, 1.0, []
    lowered = answer.lower()
    missing = [kw for kw in expected_keywords if kw.lower() not in lowered]
    matched_count = len(expected_keywords) - len(missing)
    return len(missing) == 0, matched_count / len(expected_keywords), missing


def check_source_citation(answer: str, expected_source: Optional[str]) -> bool:
    """Return True if the expected source filename appears in the answer."""
    if not expected_source:
        return False
    return expected_source.lower() in answer.lower()


def check_out_of_scope_refusal(answer: str) -> bool:
    """Return True if the answer clearly indicates the info is not in the documents."""
    lowered = answer.lower()
    return any(phrase in lowered for phrase in NOT_FOUND_PHRASES)


def answer_question_with_rag(
    question: str,
    retriever: Retriever,
    llm_service: OllamaService,
    top_k: int = 3,
) -> dict[str, Any]:
    """Retrieve top chunks and generate a grounded answer via OllamaService."""
    results = retriever.search(question, top_k=top_k)
    context_blocks = [
        f"[Source: {r.source} | chunk {r.chunk.chunk_index}]\n{r.text}"
        for r in results
    ]
    context_str = "\n\n".join(context_blocks) if context_blocks else "(No chunks retrieved)"

    user_prompt = (
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely based only on the context above and cite the source filename."
    )
    response = llm_service.chat(
        messages=[{"role": "user", "content": user_prompt}],
        system=RAG_SYSTEM_PROMPT,
        temperature=0.0,
    )
    answer = llm_service.text_from_message(response)
    return {
        "answer": answer,
        "retrieved_sources": [r.source for r in results],
        "retrieved_texts": [r.text for r in results],
    }


def evaluate_answers(
    retriever: Retriever,
    llm_service: OllamaService,
    dataset: list[dict[str, Any]],
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate end-to-end RAG answers for keyword match, citation, and refusal."""
    in_scope_results: list[dict[str, Any]] = []
    out_of_scope_results: list[dict[str, Any]] = []

    for row in dataset:
        question = row["question"]
        expected_source = row.get("expected_source")
        expected_keywords = row.get("expected_answer_keywords", [])

        output = answer_question_with_rag(
            question=question,
            retriever=retriever,
            llm_service=llm_service,
            top_k=top_k,
        )
        answer = output["answer"]

        if expected_source:
            all_kw, kw_recall, missing_kw = check_keywords(answer, expected_keywords)
            cited = check_source_citation(answer, expected_source)
            ungrounded = find_ungrounded_numbers(answer, output["retrieved_texts"], question)
            in_scope_results.append(
                {
                    "id": row.get("id"),
                    "type": row.get("type"),
                    "expected_source": expected_source,
                    "retrieved_sources": output["retrieved_sources"],
                    "all_keywords_matched": all_kw,
                    "keyword_recall": kw_recall,
                    "missing_keywords": missing_kw,
                    "cited_expected_source": cited,
                    "ungrounded_numbers": ungrounded,
                    "answer": answer,
                }
            )
        else:
            refused = check_out_of_scope_refusal(answer)
            out_of_scope_results.append(
                {
                    "id": row.get("id"),
                    "type": row.get("type"),
                    "refused_properly": refused,
                    "retrieved_sources": output["retrieved_sources"],
                    "answer": answer,
                }
            )

    n_in = len(in_scope_results)
    n_out = len(out_of_scope_results)

    return {
        "in_scope_count": n_in,
        "out_of_scope_count": n_out,
        "keyword_all_pass_rate": (
            sum(1 for r in in_scope_results if r["all_keywords_matched"]) / n_in if n_in else 0.0
        ),
        "avg_keyword_recall": (
            sum(r["keyword_recall"] for r in in_scope_results) / n_in if n_in else 0.0
        ),
        "source_citation_rate": (
            sum(1 for r in in_scope_results if r["cited_expected_source"]) / n_in if n_in else 0.0
        ),
        "out_of_scope_refusal_rate": (
            sum(1 for r in out_of_scope_results if r["refused_properly"]) / n_out if n_out else 0.0
        ),
        "ungrounded_number_rate": (
            sum(1 for r in in_scope_results if r["ungrounded_numbers"]) / n_in if n_in else 0.0
        ),
        "in_scope_results": in_scope_results,
        "out_of_scope_results": out_of_scope_results,
    }


def format_answer_report(report: dict[str, Any], label: str = "Ollama RAG") -> str:
    lines = [
        f"Answer Evaluation ({label})",
        f"In-scope: {report['in_scope_count']} | Out-of-scope: {report['out_of_scope_count']}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Keyword All-Match Rate | {report['keyword_all_pass_rate']:.4f} ({report['keyword_all_pass_rate']*100:.1f}%) |",
        f"| Avg Keyword Recall | {report['avg_keyword_recall']:.4f} ({report['avg_keyword_recall']*100:.1f}%) |",
        f"| Source Citation Rate | {report['source_citation_rate']:.4f} ({report['source_citation_rate']*100:.1f}%) |",
        f"| Out-of-Scope Refusal Rate | {report['out_of_scope_refusal_rate']:.4f} ({report['out_of_scope_refusal_rate']*100:.1f}%) |",
    ]
    return "\n".join(lines)


def main() -> None:
    model = os.getenv("OLLAMA_MODEL", "llama3.1")
    dataset = load_golden_dataset()
    retriever = build_bm25_retriever()
    llm = OllamaService(model=model)
    report = evaluate_answers(retriever=retriever, llm_service=llm, dataset=dataset)
    print(format_answer_report(report, label=model))


if __name__ == "__main__":
    main()
