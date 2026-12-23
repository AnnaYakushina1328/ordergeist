import numpy as np
import pandas as pd
import pytest

from src.drift import (
    psi,
    numeric_edges,
    numeric_counts,
    categorical_counts,
    DriftMonitor,
)


@pytest.fixture
def reference():
    rng = np.random.default_rng(2026)

    return pd.DataFrame({
        "amount_rub": rng.uniform(100, 10000, 2000),
        "account_age_days": rng.integers(0, 1000, 2000),
        "orders_last_hour": rng.integers(0, 10, 2000),
        "device_risk": rng.uniform(0, 1, 2000),
        "payment_method": rng.choice(
            ["card", "sbp", "cash"],
            2000,
        ),
        "device_missing": np.zeros(2000, dtype=int),
    })


def test_identical_distributions():
    assert psi([20, 30, 50], [20, 30, 50]) == 0


def test_shifted_distributions():
    assert psi([90, 10], [10, 90]) > 0.25


def test_zero_bins_are_finite():
    assert np.isfinite(
        psi([100, 0], [0, 100])
    )


def test_invalid_distribution():
    with pytest.raises(ValueError):
        psi([1, 2], [1, 2, 3])


def test_numeric_missing_bucket():
    series = pd.Series([1, 2, 3, np.nan])

    edges = numeric_edges(series)

    counts = numeric_counts(series, edges)

    assert counts.sum() == 4
    assert counts[-1] == 1


def test_numeric_out_of_range():
    reference = pd.Series([1, 2, 3, 4])

    edges = numeric_edges(reference)

    actual = pd.Series([-100, 100])

    assert numeric_counts(actual, edges).sum() == 2


def test_unknown_category_bucket():
    counts = categorical_counts(
        pd.Series(["card", "new", None]),
        ["card", "sbp"],
    )

    assert counts.tolist() == [1, 0, 1, 1]


def test_stable_reference(reference):
    monitor = DriftMonitor().fit(reference)

    result = monitor.compare(reference)

    assert result["status"].eq("stable").all()
    assert result["psi"].eq(0).all()


def test_amount_drift(reference):
    monitor = DriftMonitor().fit(reference)

    current = reference.copy()
    current["amount_rub"] *= 5

    result = monitor.compare(current)

    amount = result.set_index("feature").loc["amount_rub"]

    assert amount["status"] == "critical"


def test_small_sample(reference):
    monitor = DriftMonitor().fit(reference)

    result = monitor.compare(reference.head(10))

    assert result["status"].eq(
        "insufficient_data"
    ).all()


def test_missing_column(reference):
    monitor = DriftMonitor().fit(reference)

    result = monitor.compare(
        reference.drop(columns=["amount_rub"])
    )

    amount = result.set_index("feature").loc["amount_rub"]

    assert amount["status"] == "contract_error"


def test_reference_does_not_change(reference):
    monitor = DriftMonitor().fit(reference)

    before = monitor.reference["amount_rub"]["counts"].copy()

    current = reference.copy()
    current["amount_rub"] *= 10

    monitor.compare(current)

    np.testing.assert_array_equal(
        before,
        monitor.reference["amount_rub"]["counts"],
    )


def test_missing_rate_drift(reference):
    monitor = DriftMonitor().fit(reference)

    current = reference.copy()

    current.loc[:999, "device_risk"] = np.nan
    current.loc[:999, "device_missing"] = 1

    result = monitor.compare(current).set_index("feature")

    assert result.loc["device_risk", "status"] == "critical"

    assert result.loc["device_missing", "status"] == "critical"
