from evals.retrieval_eval import (
    build_bm25_retriever,
    evaluate_retrieval,
    load_golden_dataset,
)
from rag.chunker import Chunk
from rag.retriever import BM25Retriever

MIN_HIT_RATE_AT_3 = 0.90


def test_golden_dataset_has_required_fields_and_draft_status():
    rows = load_golden_dataset()
    assert len(rows) >= 50

    out_of_scope = [r for r in rows if r.get("type") == "out_of_scope"]
    assert len(out_of_scope) >= 11

    post_tuning = [r for r in rows if r.get("split") == "post_tuning"]
    assert len(post_tuning) >= 10

    for row in rows:
        assert row.get("status") == "DRAFT"
        assert row.get("question")
        assert "expected_source" in row
        assert isinstance(row.get("expected_answer_keywords"), list)
        assert row.get("type")
        assert isinstance(row.get("passage"), dict)
        assert "file" in row["passage"] and "quote" in row["passage"]


def test_bm25_retrieval_eval_meets_hit_rate_at_3_threshold():
    dataset = load_golden_dataset()
    retriever = build_bm25_retriever()
    report = evaluate_retrieval(retriever, dataset)

    assert report["in_scope_questions"] >= 25
    assert report["out_of_scope_questions"] >= 5
    assert report["hit_rates"][3] >= MIN_HIT_RATE_AT_3, (
        f"Hit Rate@3 ({report['hit_rates'][3]:.4f}) dropped below threshold {MIN_HIT_RATE_AT_3:.2f}"
    )


def test_evaluate_retrieval_computes_mrr_and_hit_rates():
    chunks = [
        Chunk("a::0", "a.md", "alpha telemetry protocol specification", 0, 0, 38),
        Chunk("b::0", "b.md", "beta calibration guide procedure", 0, 0, 32),
        Chunk("c::0", "c.md", "gamma deployment checklist notes", 0, 0, 32),
        Chunk("d::0", "d.md", "delta network topology overview", 0, 0, 31),
    ]
    retriever = BM25Retriever(chunks)
    dataset = [
        {"id": "1", "type": "factual", "question": "alpha telemetry", "expected_source": "a.md"},
        {"id": "2", "type": "factual", "question": "beta calibration", "expected_source": "b.md"},
        {"id": "3", "type": "out_of_scope", "question": "mars weather", "expected_source": None},
    ]

    report = evaluate_retrieval(retriever, dataset)
    assert report["in_scope_questions"] == 2
    assert report["out_of_scope_questions"] == 1
    assert report["hit_rates"][1] == 1.0
    assert report["hit_rates"][3] == 1.0
    assert report["mrr"] == 1.0
