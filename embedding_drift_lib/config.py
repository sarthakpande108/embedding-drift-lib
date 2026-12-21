"""
DriftConfig — lean config for the library.

No Supabase, no alerts, no OpenAI credentials.
Pure logic parameters only.
"""

import math
from dataclasses import dataclass
from numbers import Real


def _require_finite_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass
class DriftConfig:
    # Identity
    index_name: str = "default"

    # Math
    pca_components: int = 50
    n_permutations: int = 200
    significance_alpha: float = 0.05

    # Sampling
    sample_rate: float = 0.05
    elevated_sample_rate: float = 0.30
    analysis_batch_size: int = 200
    max_query_buffer_size: int = 2000
    reservoir_size: int = 2000
    n_clusters: int = 20

    # Drift severity thresholds (tune after 2 weeks of data)
    mmd_mild_threshold: float = 0.02
    mmd_significant_threshold: float = 0.08
    mmd_severe_threshold: float = 0.20

    # Coverage thresholds
    coverage_gap_alert_threshold: float = 0.15   # fraction of uncovered queries → alert
    coverage_similarity_threshold: float = 0.65  # min cosine sim to count as "covered"

    # Snapshot storage
    snapshot_dir: str = "./snapshots"

    def __post_init__(self):
        for name, value in (
            ("pca_components", self.pca_components),
            ("n_permutations", self.n_permutations),
            ("analysis_batch_size", self.analysis_batch_size),
            ("max_query_buffer_size", self.max_query_buffer_size),
            ("reservoir_size", self.reservoir_size),
            ("n_clusters", self.n_clusters),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        if self.max_query_buffer_size < self.analysis_batch_size:
            raise ValueError(
                "max_query_buffer_size must be greater than or equal to analysis_batch_size"
            )

        for name, value in (
            ("sample_rate", self.sample_rate),
            ("elevated_sample_rate", self.elevated_sample_rate),
            ("coverage_gap_alert_threshold", self.coverage_gap_alert_threshold),
            ("coverage_similarity_threshold", self.coverage_similarity_threshold),
        ):
            number = _require_finite_real(name, value)
            if not 0.0 <= number <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

        alpha = _require_finite_real("significance_alpha", self.significance_alpha)
        if not 0.0 < alpha < 1.0:
            raise ValueError("significance_alpha must be between 0 and 1 (exclusive)")

        # Plus-one Monte Carlo p-values cannot be smaller than 1 / (B + 1).
        # Because significance uses the strict p < alpha rule, alpha at or
        # below that floor can never produce a significant result.
        minimum_attainable_p = 1.0 / (self.n_permutations + 1)
        if alpha <= minimum_attainable_p:
            raise ValueError(
                "significance_alpha must exceed the minimum attainable "
                f"permutation p-value ({minimum_attainable_p:.8g}) for "
                f"n_permutations={self.n_permutations}"
            )

        thresholds = (
            ("mmd_mild_threshold", self.mmd_mild_threshold),
            ("mmd_significant_threshold", self.mmd_significant_threshold),
            ("mmd_severe_threshold", self.mmd_severe_threshold),
        )
        normalized_thresholds = []
        for name, value in thresholds:
            number = _require_finite_real(name, value)
            if number < 0.0:
                raise ValueError(f"{name} must be non-negative")
            normalized_thresholds.append(number)

        if normalized_thresholds != sorted(normalized_thresholds):
            raise ValueError(
                "MMD thresholds must be ordered: mild <= significant <= severe"
            )
