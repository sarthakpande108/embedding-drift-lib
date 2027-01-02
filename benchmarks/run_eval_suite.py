"""Single-command, reproducible drift + labeled retrieval evaluation suite.

The suite composes existing statistical and retrieval evaluators; it does not
collapse their distinct metrics into one score. Synthetic drift scenarios are
always available. Labeled retrieval comparison is optional and requires the
same queries, full qrels, candidate IDs and ordering across snapshots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.benchmark_suite import run_case
from embedding_drift_lib.evaluation_dataset import compare_labeled_jsonl


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_eval_suite(
    *,
    replicates: int = 12,
    samples: int = 64,
    dimensions: int = 12,
    permutations: int = 49,
    seed: int = 20270102,
    baseline_path: str | Path | None = None,
    current_path: str | Path | None = None,
    k: int = 5,
) -> dict[str, Any]:
    """Run deterministic synthetic drift cases and optional retrieval comparison."""
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 2:
        raise ValueError("replicates must be an integer >= 2")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 9:
        raise ValueError("samples must be an integer >= 9")
    if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions < 1:
        raise ValueError("dimensions must be a positive integer")
    if isinstance(permutations, bool) or not isinstance(permutations, int) or permutations < 1:
        raise ValueError("permutations must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if (baseline_path is None) != (current_path is None):
        raise ValueError("baseline_path and current_path must be supplied together")

    scenarios = [
        ("null_unchanged", "null", 1.0),
        ("mean_shift_0_5_std", "mean_shift", 0.5),
        ("mean_shift_1_0_std", "mean_shift", 1.0),
        ("scale_shift_1_5x", "scale_shift", 1.5),
    ]
    drift_results = []
    for index, (name, scenario, effect) in enumerate(scenarios):
        result = run_case(
            name=name,
            scenario=scenario,
            effect=effect,
            replicates=replicates,
            samples=samples,
            dimensions=dimensions,
            permutations=permutations,
            seed=seed + index * 100_000,
        )
        drift_results.append(asdict(result))

    retrieval = None
    if baseline_path is not None and current_path is not None:
        baseline = Path(baseline_path)
        current = Path(current_path)
        if not baseline.is_file():
            raise FileNotFoundError(f"baseline dataset not found: {baseline}")
        if not current.is_file():
            raise FileNotFoundError(f"current dataset not found: {current}")
        comparison = compare_labeled_jsonl(baseline, current, k=k)
        retrieval = {
            "baseline": {"path": str(baseline), "sha256": _sha256(baseline)},
            "current": {"path": str(current), "sha256": _sha256(current)},
            "k": k,
            "comparison": comparison,
        }

    return {
        "suite": "embedding-drift-and-retrieval-evaluation",
        "schema_version": 1,
        "parameters": {
            "replicates": replicates,
            "samples_per_population": samples,
            "dimensions": dimensions,
            "permutations": permutations,
            "seed": seed,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "synthetic_drift": drift_results,
        "labeled_retrieval": retrieval,
        "interpretation": {
            "drift": "Null detections estimate empirical false positives; alternatives estimate power only for the stated synthetic Gaussian shifts.",
            "retrieval": "Recall@k, MRR@k and nDCG@k are reported separately; negative deltas indicate degradation.",
            "limitations": [
                "Synthetic drift cases are not representative of production embedding traffic.",
                "Retrieval comparisons require representative labeled data and embeddings from the retriever under test.",
                "No single composite score is produced because drift significance and retrieval quality measure different properties.",
                "Wall-clock latency varies by hardware, dependency versions and system load.",
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=12)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--dimensions", type=int, default=12)
    parser.add_argument("--permutations", type=int, default=49)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--baseline", default=None, help="Baseline labeled retrieval JSONL")
    parser.add_argument("--current", default=None, help="Current labeled retrieval JSONL")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", default=None, help="Optional machine-readable JSON report")
    args = parser.parse_args()
    try:
        report = run_eval_suite(
            replicates=args.replicates,
            samples=args.samples,
            dimensions=args.dimensions,
            permutations=args.permutations,
            seed=args.seed,
            baseline_path=args.baseline,
            current_path=args.current,
            k=args.k,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
