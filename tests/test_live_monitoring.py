from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.live_monitoring import LiveMonitoring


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


@pytest.fixture
def response():
    return SimpleNamespace(
        fallback=False,
        device_missing=False,
        processing_ms=5.0,
    )


QUEUE = {
    "used": 0,
    "queue_size": 0,
    "queue_capacity": 100,
}


def test_empty_buffer(reference):
    monitor = LiveMonitoring(reference)

    result = monitor.status(QUEUE)

    assert result["total_observed"] == 0
    assert result["buffer_size"] == 0


def test_observation(reference, response):
    monitor = LiveMonitoring(reference)

    monitor.observe(reference.iloc[:1], response)

    result = monitor.status(QUEUE)

    assert result["total_observed"] == 1
    assert result["feature_rows"] == 1
    assert result["technical"]["requests"] == 1


def test_bounded_buffer(reference, response):
    monitor = LiveMonitoring(reference, capacity=3)

    for i in range(10):
        monitor.observe(
            reference.iloc[i:i + 1],
            response,
        )

    result = monitor.status(QUEUE)

    assert result["buffer_size"] == 3
    assert result["total_observed"] == 10


def test_missing_snapshot(reference, response):
    monitor = LiveMonitoring(reference)

    response.fallback = True

    monitor.observe(None, response)

    result = monitor.status(QUEUE)

    assert result["feature_rows"] == 0
    assert result["technical"]["fallback_rate"] == 1


def test_latency_scope(reference, response):
    monitor = LiveMonitoring(reference)

    monitor.observe(reference.iloc[:1], response)

    result = monitor.status(QUEUE)

    assert result["technical"]["p95_ms"] == 5
    assert result["latency_scope"] == "engine_processing"


def test_contract_break(reference, response):
    monitor = LiveMonitoring(reference)

    broken = reference.copy()
    broken["device_risk"] = 85

    for i in range(1000):
        monitor.observe(
            broken.iloc[i:i + 1],
            response,
        )

    result = monitor.status(QUEUE)

    assert result["drift_status"] == "blocked_by_contract"

    assert any(
        item["code"] == "CONTRACT_ERROR"
        for item in result["signals"]
    )
