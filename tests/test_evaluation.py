import numpy as np
import pandas as pd
import pytest

from src.common import load_config

from src.policy import (
    ReviewBudget,
    apply_policy,
)

from src.statistics import (
    order_costs,
    paired_user_bootstrap,
)

from src.evaluate import (
    make_slices,
    calibration_table,
)


def test_budget_limit():
    budget = ReviewBudget(2)

    assert budget.decide(0.9, 0.5)[0]
    assert budget.decide(0.8, 0.5)[0]

    assert budget.decide(0.7, 0.5) == (
        False,
        "budget_exhausted",
    )

    assert budget.used == 2
    assert budget.remaining == 0
    assert budget.overflow == 1


def test_low_risk_does_not_consume_budget():
    budget = ReviewBudget(3)

    assert budget.decide(0.1, 0.5) == (
        False,
        "below_threshold",
    )

    assert budget.used == 0


def test_threshold_boundary():
    budget = ReviewBudget(1)

    assert budget.decide(0.5, 0.5)[0]


def test_policy_is_online():
    review, _, budget = apply_policy(
        [0.6, 0.7, 0.99],
        threshold=0.5,
        limit=2,
    )

    # Последний заказ имеет максимальный риск,
    # но предыдущие решения уже нельзя отменить.
    assert review.tolist() == [
        True,
        True,
        False,
    ]

    assert budget.overflow == 1


def test_zero_budget():
    review, _, budget = apply_policy(
        [0.9, 0.8],
        threshold=0.5,
        limit=0,
    )

    assert not review.any()
    assert budget.overflow == 2


def test_invalid_probability():
    budget = ReviewBudget(1)

    with pytest.raises(ValueError):
        budget.decide(np.nan, 0.5)


def test_order_costs():
    costs = order_costs(
        [1, 1, 0, 0],
        [True, False, True, False],
        load_config(),
    )

    assert costs.tolist() == [
        0,
        8000,
        150,
        0,
    ]


def test_bootstrap_identical_models():
    result = paired_user_bootstrap(
        [1, 1, 2, 3],
        [0, 8000, 150, 0],
        [0, 8000, 150, 0],
        iterations=100,
    )

    assert result["mean_saving_per_order"] == 0
    assert result["ci_low"] == 0
    assert result["ci_high"] == 0
    assert not result["positive_effect_confirmed"]


def test_bootstrap_constant_improvement():
    result = paired_user_bootstrap(
        [1, 1, 2, 3, 3],
        [100] * 5,
        [50] * 5,
        iterations=100,
    )

    assert result["mean_saving_per_order"] == 50
    assert result["ci_low"] == 50
    assert result["ci_high"] == 50
    assert result["positive_effect_confirmed"]


def test_bootstrap_reproducibility():
    args = (
        [1, 1, 2, 3, 4],
        [8000, 0, 8000, 0, 0],
        [0, 150, 8000, 150, 0],
    )

    first = paired_user_bootstrap(
        *args,
        iterations=100,
        seed=2026,
    )

    second = paired_user_bootstrap(
        *args,
        iterations=100,
        seed=2026,
    )

    assert first == second


def test_bootstrap_user_count():
    result = paired_user_bootstrap(
        [1, 1, 1, 2, 2, 3],
        [100] * 6,
        [50] * 6,
        iterations=100,
    )

    assert result["users"] == 3
    assert result["orders"] == 6


def test_bootstrap_empty_input():
    with pytest.raises(ValueError):
        paired_user_bootstrap([], [], [])


def test_calibration_preserves_rows():
    y = np.array([0, 1] * 53)
    p = np.linspace(0, 1, len(y))

    table = calibration_table(y, p)

    assert table["rows"].sum() == len(y)
    assert table["positives"].sum() == y.sum()
    assert len(table) == 10


def test_calibration_small_sample():
    table = calibration_table(
        [0, 1],
        [0.1, 0.9],
    )

    assert len(table) == 2
    assert table["rows"].sum() == 2


def test_slice_boundaries():
    frame = pd.DataFrame({
        "account_age_days": [6, 7, 10],
        "amount_rub": [19999, 20000, 30000],
        "device_risk": [0.79, 0.8, np.nan],
        "orders_last_hour": [0, 1, 2],
        "device_missing": [0, 0, 1],
        "payment_method": ["card", "sbp", "card"],
    })

    slices = make_slices(
        frame,
        load_config(),
    )

    assert slices["new_accounts"].tolist() == [
        True, False, False
    ]

    assert slices["expensive_orders"].tolist() == [
        False, True, True
    ]

    assert slices["high_device_risk"].tolist() == [
        False, True, False
    ]

    assert slices["frequent_and_risky"].tolist() == [
        False, True, False
    ]
