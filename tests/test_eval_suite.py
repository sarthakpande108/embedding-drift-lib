import json

import pytest

from benchmarks.run_eval_suite import run_eval_suite


def _write_dataset(path, *, regressed=False):
    rows = [
        {
            "query_id": "q-1",
            "query_embedding": [1.0, 0.0],
            "relevance_judgments": {"relevant-1": 1},
            "candidates": [
                {"doc_id": "relevant-1", "embedding": [0.9, 0.1] if not regressed else [0.0, 1.0]},
                {"doc_id": "other-1", "embedding": [0.0, 1.0] if not regressed else [1.0, 0.0]},
            ],
        },
        {
            "query_id": "q-2",
            "query_embedding": [0.0, 1.0],
            "relevance_judgments": {"relevant-2": 1},
            "candidates": [
                {"doc_id": "relevant-2", "embedding": [0.1, 0.9] if not regressed else [1.0, 0.0]},
                {"doc_id": "other-2", "embedding": [1.0, 0.0] if not regressed else [0.0, 1.0]},
            ],
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_suite_runs_synthetic_drift_and_labeled_retrieval(tmp_path):
    baseline, current = tmp_path / "baseline.jsonl", tmp_path / "current.jsonl"
    _write_dataset(baseline)
    _write_dataset(current, regressed=True)

    report = run_eval_suite(
        replicates=2,
        samples=16,
        dimensions=4,
        permutations=23,
        seed=42,
        baseline_path=baseline,
        current_path=current,
        k=1,
    )

    assert report["suite"] == "embedding-drift-and-retrieval-evaluation"
    assert report["schema_version"] == 1
    assert [item["name"] for item in report["synthetic_drift"]] == [
        "null_unchanged",
        "mean_shift_0_5_std",
        "mean_shift_1_0_std",
        "scale_shift_1_5x",
    ]
    assert all(item["replicates"] == 2 for item in report["synthetic_drift"])
    assert len(report["labeled_retrieval"]["baseline"]["sha256"]) == 64
    assert len(report["labeled_retrieval"]["current"]["sha256"]) == 64
    delta = report["labeled_retrieval"]["comparison"]["delta_current_minus_baseline"]
    assert delta["recall@1"] == -1.0


def test_suite_requires_both_retrieval_snapshots_or_neither():
    with pytest.raises(ValueError, match="must be supplied together"):
        run_eval_suite(
            replicates=2,
            samples=16,
            dimensions=4,
            permutations=23,
            baseline_path="baseline.jsonl",
        )


def test_suite_rejects_invalid_reproducibility_parameters():
    with pytest.raises(ValueError, match="replicates"):
        run_eval_suite(replicates=1)
    with pytest.raises(ValueError, match="seed"):
        run_eval_suite(seed=-1)
