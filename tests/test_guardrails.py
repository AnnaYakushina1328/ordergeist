import pytest

from src.guardrails import Guardrails


def test_healthy_window():
    guard = Guardrails()

    result = guard.observe(
        [False] * 1000,
        [15.0] * 1000,
    )

    assert result["decision"] == "continue"


def test_error_rollback():
    guard = Guardrails()

    errors = [True] * 200 + [False] * 800
    latencies = [15.0] * 1000

    first = guard.observe(errors, latencies)
    second = guard.observe(errors, latencies)

    assert first["decision"] == "hold"
    assert second["decision"] == "rollback"


def test_latency_rollback():
    guard = Guardrails()

    errors = [False] * 1000
    latencies = [150.0] * 1000

    assert guard.observe(
        errors, latencies
    )["decision"] == "hold"

    assert guard.observe(
        errors, latencies
    )["decision"] == "rollback"


def test_small_window():
    guard = Guardrails()

    for _ in range(5):
        result = guard.observe(
            [True] * 50,
            [200.0] * 50,
        )

        assert result["decision"] == "hold"


def test_healthy_window_resets_streak():
    guard = Guardrails()

    guard.observe(
        [True] * 1000,
        [15.0] * 1000,
    )

    guard.observe(
        [False] * 1000,
        [15.0] * 1000,
    )

    result = guard.observe(
        [True] * 1000,
        [15.0] * 1000,
    )

    assert result["decision"] == "hold"
    assert result["error_streak"] == 1


def test_exact_boundary():
    guard = Guardrails()

    result = guard.observe(
        [True] * 10 + [False] * 990,
        [100.0] * 1000,
    )

    assert result["decision"] == "continue"


def test_independent_violations():
    guard = Guardrails()

    guard.observe(
        [True] * 1000,
        [15.0] * 1000,
    )

    result = guard.observe(
        [False] * 1000,
        [150.0] * 1000,
    )

    assert result["decision"] == "hold"


def test_empty_window():
    guard = Guardrails()

    assert guard.observe(
        [], []
    )["decision"] == "hold"


def test_invalid_lengths():
    guard = Guardrails()

    with pytest.raises(ValueError):
        guard.observe([False], [])


def test_invalid_latency():
    guard = Guardrails()

    with pytest.raises(ValueError):
        guard.observe([False], [-1])
