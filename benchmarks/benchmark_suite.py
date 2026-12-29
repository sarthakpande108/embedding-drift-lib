"""Reproducible benchmark suite for embedding drift detection.

This is a controlled synthetic benchmark, not a production-quality claim.
It estimates empirical Type-I error under the null and detection power for
predefined mean- and scale-shift alternatives. Hardware-specific timings are
reported separately from statistical results.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from dataclasses import asdict, dataclass

import numpy as np

from embedding_drift_lib import DriftAnalyser, DriftConfig


@dataclass(frozen=True)
class CaseResult:
    name: str
    detections: int
    replicates: int
    rate: float
    ci_low: float
    ci_high: float
    median_ms: float
    p95_ms: float


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if isinstance(successes, bool) or isinstance(trials, bool):
        raise ValueError("successes and trials must be integers")
    if not isinstance(successes, int) or not isinstance(trials, int):
        raise ValueError("successes and trials must be integers")
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("require trials > 0 and 0 <= successes <= trials")
    if not np.isfinite(z) or z <= 0:
        raise ValueError("z must be finite and positive")

    proportion = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    centre = (proportion + z2 / (2.0 * trials)) / denominator
    margin = (
        z
        * np.sqrt(
            proportion * (1.0 - proportion) / trials
            + z2 / (4.0 * trials * trials)
        )
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def make_populations(
    rng: np.random.Generator,
    *,
    scenario: str,
    samples: int,
    dimensions: int,
    effect: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate equal-sized populations with a documented distribution change."""
    reference = rng.normal(0.0, 1.0, size=(samples, dimensions))
    if scenario == "null":
        current = rng.normal(0.0, 1.0, size=(samples, dimensions))
    elif scenario == "mean_shift":
        current = rng.normal(effect, 1.0, size=(samples, dimensions))
    elif scenario == "scale_shift":
        current = rng.normal(0.0, effect, size=(samples, dimensions))
    else:
        raise ValueError(f"unsupported scenario: {scenario}")
    return reference, current


def run_case(
    *,
    name: str,
    scenario: str,
    effect: float,
    replicates: int,
    samples: int,
    dimensions: int,
    permutations: int,
    seed: int,
) -> CaseResult:
    detections = 0
    durations_ms: list[float] = []
    config = DriftConfig(
        index_name="synthetic-benchmark",
        pca_components=min(8, dimensions, samples - 1),
        n_permutations=permutations,
        significance_alpha=0.05,
    )

    for replicate in range(replicates):
        rng = np.random.default_rng(seed + replicate)
        reference, current = make_populations(
            rng,
            scenario=scenario,
            samples=samples,
            dimensions=dimensions,
            effect=effect,
        )
        analyser = DriftAnalyser(config)
        started = time.perf_counter()
        report = analyser.analyse(reference, current)
        durations_ms.append((time.perf_counter() - started) * 1000.0)
        detections += int(report.is_statistically_significant)

    low, high = wilson_interval(detections, replicates)
    return CaseResult(
        name=name,
        detections=detections,
        replicates=replicates,
        rate=detections / replicates,
        ci_low=low,
        ci_high=high,
        median_ms=statistics.median(durations_ms),
        p95_ms=float(np.percentile(durations_ms, 95)),
    )


def render_markdown(results: list[CaseResult], args: argparse.Namespace) -> str:
    lines = [
        "# Synthetic embedding-drift benchmark",
        "",
        (
            f"Seed: {args.seed}; replicates per case: {args.replicates}; "
            f"samples per population: {args.samples}; dimensions: {args.dimensions}; "
            f"permutations: {args.permutations}."
        ),
        "",
        "| Case | Detections | Rate (95% Wilson CI) | Median ms | p95 ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result.name} | {result.detections}/{result.replicates} "
            f"| {result.rate:.1%} ({result.ci_low:.1%}–{result.ci_high:.1%}) "
            f"| {result.median_ms:.2f} | {result.p95_ms:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The null case estimates the empirical false-positive rate for this configuration.",
            "- Alternative cases estimate detection power for the stated synthetic changes.",
            "- Wilson intervals show uncertainty; small replicate counts produce wide intervals.",
            "- Mean and scale shifts are simplified Gaussian alternatives, not representative RAG traffic.",
            "- Runtime depends on hardware, dependency versions, and system load.",
            "- This benchmark does not measure detection delay or retrieval-quality degradation.",
            "- Do not use these results to select production thresholds without representative data.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=30)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--dimensions", type=int, default=16)
    parser.add_argument("--permutations", type=int, default=99)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--json-output", default=None)
    args = parser.parse_args()

    if args.replicates < 2:
        parser.error("replicates must be at least 2 to estimate uncertainty")
    if args.samples < 9:
        parser.error("samples must be at least 9 for the PCA benchmark")
    if args.dimensions < 1 or args.permutations < 1:
        parser.error("dimensions and permutations must be positive")
    if args.seed < 0:
        parser.error("seed must be non-negative")

    cases = [
        ("Null / unchanged", "null", 1.0),
        ("Mean shift (+0.5 std)", "mean_shift", 0.5),
        ("Mean shift (+1.0 std)", "mean_shift", 1.0),
        ("Scale shift (1.5x std)", "scale_shift", 1.5),
    ]
    results = [
        run_case(
            name=name,
            scenario=scenario,
            effect=effect,
            replicates=args.replicates,
            samples=args.samples,
            dimensions=args.dimensions,
            permutations=args.permutations,
            seed=args.seed + index * 100_000,
        )
        for index, (name, scenario, effect) in enumerate(cases)
    ]

    print(render_markdown(results, args))
    if args.json_output:
        payload = {
            "parameters": vars(args),
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "platform": platform.platform(),
            },
            "results": [asdict(result) for result in results],
        }
        with open(args.json_output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")


if __name__ == "__main__":
    main()
