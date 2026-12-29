import pytest

from benchmarks.benchmark_suite import make_populations, wilson_interval


def test_wilson_interval_contains_observed_rate():
    low, high = wilson_interval(5, 10)
    assert 0.0 <= low < 0.5 < high <= 1.0


@pytest.mark.parametrize(
    ("successes", "trials"),
    [(-1, 10), (11, 10), (0, 0), (True, 10), (1.0, 10)],
)
def test_wilson_interval_rejects_invalid_counts(successes, trials):
    with pytest.raises(ValueError):
        wilson_interval(successes, trials)


def test_wilson_interval_is_exact_at_boundaries():
    low_zero, high_zero = wilson_interval(0, 20)
    low_all, high_all = wilson_interval(20, 20)
    assert low_zero == 0.0
    assert high_all == 1.0
    assert high_zero < 0.2
    assert low_all > 0.8


def test_population_generation_is_reproducible():
    import numpy as np

    first = make_populations(
        np.random.default_rng(7),
        scenario="mean_shift",
        samples=12,
        dimensions=4,
        effect=0.5,
    )
    second = make_populations(
        np.random.default_rng(7),
        scenario="mean_shift",
        samples=12,
        dimensions=4,
        effect=0.5,
    )
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_population_generation_rejects_unknown_scenario():
    import numpy as np

    with pytest.raises(ValueError, match="unsupported scenario"):
        make_populations(
            np.random.default_rng(1),
            scenario="unknown",
            samples=12,
            dimensions=4,
            effect=1.0,
        )
