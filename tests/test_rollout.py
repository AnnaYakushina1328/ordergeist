import pytest

from src.rollout import RolloutController
from src.registry import ModelRegistry


def test_stable_route():
    controller = RolloutController()

    assert controller.route("user-1") == "v1"


def test_shadow_route():
    controller = RolloutController()
    controller.start_shadow()

    assert controller.plan("user-1") == (
        "v1", "v2"
    )


def test_canary_assignment_is_stable():
    controller = RolloutController()
    controller.start_shadow()
    controller.start_canary(0.1)

    versions = {
        controller.route("user-42")
        for _ in range(100)
    }

    assert len(versions) == 1


def test_canary_distribution():
    controller = RolloutController()
    controller.start_shadow()
    controller.start_canary(0.1)

    share = sum(
        controller.route(f"user-{i}") == "v2"
        for i in range(10000)
    ) / 10000

    assert 0.08 <= share <= 0.12


def test_assignment_reproducibility():
    first = RolloutController()
    second = RolloutController()

    assert first.bucket("user-1") == second.bucket(
        "user-1"
    )


def test_rollback_routes_everyone_to_stable():
    controller = RolloutController()
    controller.start_shadow()
    controller.start_canary(0.1)

    controller.rollback("Тестовая авария")

    assert all(
        controller.route(f"user-{i}") == "v1"
        for i in range(1000)
    )

    assert controller.status()["candidate_share"] == 0


def test_rollback_history():
    controller = RolloutController()
    controller.start_shadow()
    controller.start_canary(0.1)
    controller.rollback("Ошибка")

    assert len(controller.history) == 3
    assert controller.history[-1]["to"] == "rollback"


def test_canary_requires_shadow():
    controller = RolloutController()

    with pytest.raises(RuntimeError):
        controller.start_canary()


def test_invalid_share():
    controller = RolloutController()
    controller.start_shadow()

    with pytest.raises(ValueError):
        controller.start_canary(1.5)


def test_registry_incompatible_features():
    registry = ModelRegistry()

    registry.register("v1", {
        "name": "rule",
        "version": "v1",
        "features": ["amount", "risk"],
        "threshold": 0.5,
    })

    with pytest.raises(ValueError):
        registry.register("v2", {
            "name": "logistic",
            "version": "v2",
            "features": ["risk", "amount"],
            "threshold": 0.5,
        })


def test_registry_invalid_threshold():
    registry = ModelRegistry()

    with pytest.raises(ValueError):
        registry.register("v1", {
            "name": "rule",
            "version": "v1",
            "features": ["amount"],
            "threshold": 2.0,
        })


def test_registry_duplicate_version():
    registry = ModelRegistry()

    bundle = {
        "name": "rule",
        "version": "v1",
        "features": ["amount"],
        "threshold": 0.5,
    }

    registry.register("v1", bundle)

    with pytest.raises(ValueError):
        registry.register("v1", bundle)
