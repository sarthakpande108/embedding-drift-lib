import json

import pytest

from embedding_drift_lib.evaluation_dataset import (
    compare_labeled_jsonl,
    evaluate_labeled_jsonl,
    load_labeled_jsonl,
)


def _write(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _rows(current=False):
    return [
        {
            "query_id": "q-1",
            "query_embedding": [1.0, 0.0],
            "relevance_judgments": {"d-relevant": 2, "d-missed": 1},
            "candidates": [
                {"doc_id": "d-relevant", "embedding": [0.9, 0.1] if not current else [0.0, 1.0]},
                {"doc_id": "d-other", "embedding": [0.0, 1.0] if not current else [1.0, 0.0]},
            ],
        },
        {
            "query_id": "q-2",
            "query_embedding": [0.0, 1.0],
            "relevance_judgments": {"d2-relevant": 1},
            "candidates": [
                {"doc_id": "d2-relevant", "embedding": [0.1, 0.9]},
                {"doc_id": "d2-other", "embedding": [1.0, 0.0]},
            ],
        },
    ]


def test_recall_denominator_includes_relevant_docs_not_retrieved(tmp_path):
    baseline = tmp_path / "baseline.jsonl"
    _write(baseline, _rows())
    result = evaluate_labeled_jsonl(baseline, k=1)
    # q-1 has two relevant documents, but only one is in the candidate pool.
    assert result["metrics"]["recall@1"] == 0.75


def test_snapshot_comparison_detects_quality_regression(tmp_path):
    baseline, current = tmp_path / "baseline.jsonl", tmp_path / "current.jsonl"
    _write(baseline, _rows())
    _write(current, _rows(current=True))
    comparison = compare_labeled_jsonl(baseline, current, k=1)
    assert comparison["baseline"]["metrics"]["recall@1"] == 0.75
    assert comparison["current"]["metrics"]["recall@1"] == 0.25
    assert comparison["delta_current_minus_baseline"]["recall@1"] == -0.5


def test_rejects_mismatched_query_ids_and_qrels(tmp_path):
    baseline, current = tmp_path / "baseline.jsonl", tmp_path / "current.jsonl"
    _write(baseline, _rows())
    changed = _rows()
    changed[0]["relevance_judgments"]["d-missed"] = 0
    _write(current, changed)
    with pytest.raises(ValueError, match="relevance judgments differ"):
        compare_labeled_jsonl(baseline, current)


def test_rejects_duplicate_query_ids_and_invalid_vectors(tmp_path):
    path = tmp_path / "bad.jsonl"
    rows = _rows()
    _write(path, rows + [rows[0]])
    with pytest.raises(ValueError, match="duplicate query_id"):
        load_labeled_jsonl(path)
    rows[0]["query_embedding"] = [float("nan"), 0.0]
    _write(path, rows)
    with pytest.raises(ValueError, match="finite non-empty"):
        load_labeled_jsonl(path)


def test_rejects_different_candidate_pools(tmp_path):
    baseline, current = tmp_path / "baseline.jsonl", tmp_path / "current.jsonl"
    _write(baseline, _rows())
    changed = _rows()
    changed[0]["candidates"].reverse()
    _write(current, changed)
    with pytest.raises(ValueError, match="candidate doc_id order differs"):
        compare_labeled_jsonl(baseline, current)
