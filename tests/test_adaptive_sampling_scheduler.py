import math

import pytest

from embedding_drift_lib.sampler import AdaptiveSamplingScheduler


@pytest.mark.parametrize(
    "kwargs",
    [
        {"baseline_rate": -0.1},
        {"baseline_rate": 1.1},
        {"elevated_rate": -0.1},
        {"elevated_rate": 1.1},
        {"baseline_rate": float("nan")},
        {"elevated_rate": float("inf")},
        {"mmd_warning_threshold": float("nan")},
        {"mmd_warning_threshold": -0.01},
        {"baseline_rate": True},
    ],
)
def test_scheduler_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        AdaptiveSamplingScheduler(**kwargs)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -0.01, True, "0.1"])
def test_scheduler_rejects_invalid_mmd_observations(value):
    scheduler = AdaptiveSamplingScheduler()
    with pytest.raises(ValueError):
        scheduler.update(value)
    assert scheduler._recent == []


def test_scheduler_enters_elevated_mode_and_backs_off_without_going_below_baseline():
    scheduler = AdaptiveSamplingScheduler(
        baseline_rate=0.05,
        elevated_rate=0.30,
        mmd_warning_threshold=0.04,
    )
    scheduler.update(0.08)
    assert scheduler.current_rate == 0.30

    for _ in range(20):
        scheduler.update(0.0)
    assert scheduler.current_rate >= scheduler.baseline_rate
    assert math.isclose(scheduler.current_rate, 0.05, abs_tol=1e-12)


def test_scheduler_rejects_non_finite_observation_without_poisoning_recent_window():
    scheduler = AdaptiveSamplingScheduler()
    scheduler.update(0.01)
    with pytest.raises(ValueError, match="finite"):
        scheduler.update(float("nan"))
    assert scheduler._recent == [0.01]


def test_baseline_rate_above_elevated_target_remains_the_sampling_floor():
    scheduler = AdaptiveSamplingScheduler(
        baseline_rate=1.0,
        elevated_rate=0.3,
        mmd_warning_threshold=0.02,
    )
    assert scheduler.elevated_rate == 1.0
    scheduler.update(0.5)
    assert scheduler.current_rate == 1.0
    scheduler.update(0.0)
    assert scheduler.current_rate == 1.0
