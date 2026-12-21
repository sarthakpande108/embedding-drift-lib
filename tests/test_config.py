import numpy as np
import pytest

from embedding_drift_lib.config import DriftConfig


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("sample_rate", -0.01),
        ("sample_rate", 1.01),
        ("sample_rate", np.nan),
        ("sample_rate", np.inf),
        ("sample_rate", True),
        ("elevated_sample_rate", -0.01),
        ("elevated_sample_rate", 1.01),
        ("coverage_gap_alert_threshold", np.nan),
        ("coverage_similarity_threshold", -0.1),
    ],
)
def test_config_rejects_invalid_probability_parameters(name, value):
    with pytest.raises(ValueError, match=name):
        DriftConfig(**{name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("pca_components", 0),
        ("pca_components", True),
        ("pca_components", 1.5),
        ("n_permutations", 0),
        ("n_permutations", True),
        ("reservoir_size", 0),
        ("n_clusters", -1),
        ("analysis_batch_size", True),
        ("max_query_buffer_size", 0),
    ],
)
def test_config_rejects_invalid_positive_integer_parameters(name, value):
    with pytest.raises(ValueError, match=name):
        DriftConfig(**{name: value})


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.1, np.nan, np.inf, True])
def test_config_rejects_invalid_significance_alpha(alpha):
    with pytest.raises(ValueError, match="significance_alpha"):
        DriftConfig(significance_alpha=alpha)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("mmd_mild_threshold", -0.01),
        ("mmd_significant_threshold", np.nan),
        ("mmd_severe_threshold", np.inf),
    ],
)
def test_config_rejects_invalid_mmd_threshold_values(name, value):
    with pytest.raises(ValueError, match=name):
        DriftConfig(**{name: value})


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "mmd_mild_threshold": 0.1,
            "mmd_significant_threshold": 0.05,
            "mmd_severe_threshold": 0.2,
        },
        {
            "mmd_mild_threshold": 0.02,
            "mmd_significant_threshold": 0.2,
            "mmd_severe_threshold": 0.1,
        },
    ],
)
def test_config_rejects_inconsistent_threshold_and_sampling_order(kwargs):
    with pytest.raises(ValueError):
        DriftConfig(**kwargs)


def test_config_accepts_valid_boundary_rates_and_ordered_thresholds():
    config = DriftConfig(
        sample_rate=0.0,
        elevated_sample_rate=1.0,
        significance_alpha=0.01,
        mmd_mild_threshold=0.0,
        mmd_significant_threshold=0.1,
        mmd_severe_threshold=0.2,
        coverage_gap_alert_threshold=0.0,
        coverage_similarity_threshold=1.0,
        reservoir_size=1,
        n_clusters=1,
    )

    assert config.sample_rate == 0.0
    assert config.elevated_sample_rate == 1.0
    assert config.significance_alpha == 0.01


def test_config_rejects_significance_alpha_at_permutation_resolution_floor():
    # Plus-one correction makes 1 / (B + 1) the smallest attainable p-value.
    with pytest.raises(ValueError, match="minimum attainable permutation p-value"):
        DriftConfig(n_permutations=199, significance_alpha=0.005)


def test_config_accepts_alpha_above_permutation_resolution_floor():
    config = DriftConfig(n_permutations=199, significance_alpha=0.0050001)
    assert config.significance_alpha == pytest.approx(0.0050001)
