"""Reproducible synthetic benchmark for the public drift analyser.

The benchmark measures statistical false positives under the null, detection
rate under a controlled mean shift, balanced accuracy, and wall-clock latency.
Results are hardware-specific and should be compared only on similar runners.
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from embedding_drift_lib import DriftAnalyser, DriftConfig


def run_case(
    *,
    shift: float,
    replicates: int,
    samples: int,
    dimensions: int,
    permutations: int,
    seed: int,
) -> tuple[int, list[float]]:
    significant = 0
    durations_ms: list[float] = []

    for replicate in range(replicates):
        rng = np.random.default_rng(seed + replicate)
        reference = rng.normal(0.0, 1.0, size=(samples, dimensions))
        current = rng.normal(shift, 1.0, size=(samples, dimensions))
        config = DriftConfig(
            index_name="synthetic-benchmark",
            pca_components=min(8, dimensions, samples - 1),
            n_permutations=permutations,
            significance_alpha=0.05,
        )
        analyser = DriftAnalyser(config)

        started = time.perf_counter()
        report = analyser.analyse(reference, current)
        durations_ms.append((time.perf_counter() - started) * 1000.0)
        significant += int(report.is_statistically_significant)

    return significant, durations_ms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--dimensions", type=int, default=16)
    parser.add_argument("--permutations", type=int, default=99)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    if min(args.replicates, args.samples, args.dimensions, args.permutations) < 1:
        parser.error("replicates, samples, dimensions, and permutations must be positive")
    if args.samples < 9:
        parser.error("samples must be at least 9 for the PCA benchmark")

    null_hits, null_times = run_case(
        shift=0.0,
        replicates=args.replicates,
        samples=args.samples,
        dimensions=args.dimensions,
        permutations=args.permutations,
        seed=args.seed,
    )
    shifted_hits, shifted_times = run_case(
        shift=1.0,
        replicates=args.replicates,
        samples=args.samples,
        dimensions=args.dimensions,
        permutations=args.permutations,
        seed=args.seed + 10_000,
    )

    false_positive_rate = null_hits / args.replicates
    detection_rate = shifted_hits / args.replicates
    balanced_accuracy = ((1.0 - false_positive_rate) + detection_rate) / 2.0
    null_median_ms = statistics.median(null_times)
    shifted_median_ms = statistics.median(shifted_times)

    print("### Synthetic embedding-drift benchmark")
    print()
    print(
        f"Seed: {args.seed}; replicates per case: {args.replicates}; "
        f"samples per population: {args.samples}; dimensions: {args.dimensions}; "
        f"permutations: {args.permutations}."
    )
    print()
    print("| Synthetic case | Significant runs | Rate | Median analysis (ms) |")
    print("|---|---:|---:|---:|")
    print(
        f"| Same distribution (false positives) | {null_hits}/{args.replicates} "
        f"| {false_positive_rate:.1%} | {null_median_ms:.2f} |"
    )
    print(
        f"| Mean shift (+1.0 std; detections) | {shifted_hits}/{args.replicates} "
        f"| {detection_rate:.1%} | {shifted_median_ms:.2f} |"
    )
    print()
    print(f"**Balanced accuracy:** {balanced_accuracy:.1%}")
    print()
    print(
        "Interpretation: this controlled benchmark measures one null and one "
        "mean-shift alternative. It is not a substitute for calibration on "
        "representative production embedding populations."
    )


if __name__ == "__main__":
    main()
