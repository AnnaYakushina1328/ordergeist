import numpy as np
import pandas as pd
import pytest

from src.monitor import (
    MonitoringSystem,
    technical_metrics,
)


@pytest.fixture
def reference():
    rng = np.random.default_rng(2026)

    return pd.DataFrame({
        "amount_rub": rng.uniform(100, 10000, 2000),
        "account_age_days": rng.integers(0, 1000, 2000),
        "payment_method": ["card"] * 2000,
        "orders_last_hour": rng.integers(0, 10, 2000),
        "device_risk": rng.uniform(0, 1, 2000),
        "device_missing": [0] * 2000,
    })


def codes(result):
    return {
        item["code"]
        for item in result["signals"]
    }


def test_normal_window(reference):
    result = MonitoringSystem(reference).evaluate(
        reference
    )

    assert not result["signals"]


def test_contract_break(reference):
    monitor = MonitoringSystem(reference)

    broken = reference.copy()
    broken.loc[:399, "device_risk"] = 85

    result = monitor.evaluate(broken)

    assert "CONTRACT_ERROR" in codes(result)

    assert result["drift_status"] == (
        "blocked_by_contract"
    )

    assert "DATA_DRIFT" not in codes(result)


def test_contract_recovery(reference):
    monitor = MonitoringSystem(reference)

    broken = reference.copy()
    broken["device_risk"] = 85

    monitor.evaluate(broken)

    result = monitor.evaluate(reference)

    assert "CONTRACT_ERROR" not in codes(result)
    assert result["drift_status"] == "evaluated"


def test_distribution_shift(reference):
    monitor = MonitoringSystem(reference)

    shifted = reference.copy()
    shifted["amount_rub"] *= 5

    result = monitor.evaluate(shifted)

    assert "DATA_DRIFT" in codes(result)
    assert "CONTRACT_ERROR" not in codes(result)


def test_drift_does_not_trigger_training(reference):
    shifted = reference.copy()
    shifted["amount_rub"] *= 10

    result = MonitoringSystem(reference).evaluate(
        shifted
    )

    assert not result["automatic_retraining"]


def test_unknown_category(reference):
    changed = reference.copy()
    changed["payment_method"] = "new_method"

    result = MonitoringSystem(reference).evaluate(
        changed
    )

    assert "UNKNOWN_CATEGORY" in codes(result)


def test_technical_error(reference):
    events = [
        {
            "error": i < 100,
            "fallback": i < 100,
            "processing_ms": 10,
        }
        for i in range(1000)
    ]

    result = MonitoringSystem(reference).evaluate(
        reference,
        events=events,
    )

    assert "TECHNICAL_ERROR" in codes(result)
    assert "FALLBACK_HIGH" in codes(result)


def test_latency_error(reference):
    events = [
        {"processing_ms": 150}
        for _ in range(1000)
    ]

    result = MonitoringSystem(reference).evaluate(
        reference,
        events=events,
    )

    assert "LATENCY_ERROR" in codes(result)


def test_low_traffic(reference):
    events = [
        {
            "error": True,
            "processing_ms": 150,
        }
        for _ in range(10)
    ]

    result = MonitoringSystem(reference).evaluate(
        reference,
        events=events,
    )

    assert "TECHNICAL_ERROR" not in codes(result)


def test_budget_signal(reference):
    result = MonitoringSystem(reference).evaluate(
        reference,
        budget={
            "processed_orders": 50000,
            "used": 2500,
        },
    )

    assert "BUDGET_RISK" in codes(result)


def test_no_fake_latency():
    result = technical_metrics([
        {"processing_ms": None},
    ])

    assert result["p95_ms"] is None


def test_empty_technical_window():
    result = technical_metrics([])

    assert result["requests"] == 0
    assert result["error_rate"] is None
