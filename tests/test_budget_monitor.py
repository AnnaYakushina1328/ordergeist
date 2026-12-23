import pytest

from src.budget_monitor import budget_status


def test_initial_budget():
    result = budget_status(0, 0)

    assert result["remaining"] == 3000
    assert result["status"] == "stable"


def test_normal_budget():
    result = budget_status(100000, 1500)

    assert result["status"] == "stable"
    assert result["projected_exhaustion_order"] == pytest.approx(
        200000
    )


def test_early_exhaustion_prediction():
    result = budget_status(50000, 2000)

    assert result["projected_early_exhaustion"]

    assert result["projected_exhaustion_order"] == pytest.approx(
        75000
    )

    assert result["status"] == "warning"


def test_exhausted_budget():
    result = budget_status(90000, 3000)

    assert result["remaining"] == 0
    assert result["early_exhaustion"]
    assert result["status"] == "critical"


def test_high_utilization():
    result = budget_status(190000, 2900)

    assert result["status"] == "critical"


def test_queue_warning():
    result = budget_status(
        10000,
        100,
        queue_size=95,
    )

    assert result["status"] == "warning"


def test_no_reviews():
    result = budget_status(10000, 0)

    assert result["orders_until_exhaustion"] is None


def test_invalid_budget():
    with pytest.raises(ValueError):
        budget_status(10000, 3001)


def test_invalid_queue():
    with pytest.raises(ValueError):
        budget_status(
            10000,
            100,
            queue_size=101,
        )


def test_month_end_exhaustion():
    result = budget_status(200000, 3000)

    assert not result["early_exhaustion"]
