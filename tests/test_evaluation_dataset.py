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
    # Two-dimensional toy embeddings with explicit, query-level relevance judgments.
    return [
        {
            "query_id": "q-1",
            "query_embedding": [1.0, 0.0],
            "candidates": [
                {"doc_id": "d-relevant", "embedding": [0.9, 0.1] if not current else [0.0, 1.0], "relevance": 2},
                {"doc_id": "d-other", "embedding": [0.0, 1.0] if not current else [1.0, 0.0], "relevance": 0},
            ],
        },
        {
            "query_id": "q-2",
            "query_embedding": [0.0, 1.0],
            "candidates": [
                {"doc_id": "d2-relevant", "embedding": [0.1, 0.9], "relevance": 1},
                {"doc_id": "d2-other", "embedding": [1.0, 0.0], "relevance": 0},
            ],
        },
    ]


def test_labeled_dataset_evaluation_and_snapshot_comparison(tmp_path):
    baseline, current = tmp_path / "baseline.jsonl", tmp_path / "current.jsonl"
    _write(baseline, _rows())
    _write(current, _rows(current=True))

    result = evaluate_labeled_jsonl(baseline, k=1)
    comparison = compare_labeled_jsonl(baseline, current, k=1)

    assert result["queries"] == 2
    assert result["metrics"]["recall@1"] == 1.0
    assert comparison["baseline"]["metrics"]["recall@1"] == 1.0
    assert comparison["current"]["metrics"]["recall@1"] == 0.5
    assert comparison["delta_current_minus_baseline"]["recall@1"] == -0.5


def test_rejects_mismatched_query_ids_and_relevance(tmp_path):
    baseline, current = tmp_path / "baseline.jsonl", tmp_path / "current.jsonl"
    _write(baseline, _rows())
    changed = _rows()
    changed[0]["candidates"][0]["relevance"] = 0
    _write(current, changed)
    with pytest.raises(ValueError, match="relevance labels differ"):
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
