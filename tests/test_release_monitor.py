import pytest

from src.rollout import RolloutController
from src.guardrails import Guardrails
from src.release_monitor import ReleaseMonitor
from src.review_queue import ReviewQueue


@pytest.fixture
def system():
    controller = RolloutController()

    controller.start_shadow()
    controller.start_canary(0.1)

    guardrails = Guardrails(
        min_requests=10,
        consecutive_bad_windows=2,
    )

    monitor = ReleaseMonitor(
        controller,
        guardrails,
    )

    return controller, monitor


def send_window(
    monitor,
    minute,
    version="v2",
    error=False,
    latency=15,
    count=10,
):
    for i in range(count):
        monitor.observe(
            minute * 60 + i / count,
            version,
            error,
            latency,
        )


def test_automatic_error_rollback(system):
    controller, monitor = system

    send_window(monitor, 0, error=True)
    send_window(monitor, 1, error=True)

    assert controller.mode == "canary"

    monitor.close_window()

    assert controller.mode == "rollback"
    assert controller.share == 0


def test_automatic_latency_rollback(system):
    controller, monitor = system

    send_window(monitor, 0, latency=150)
    send_window(monitor, 1, latency=150)

    monitor.close_window()

    assert controller.mode == "rollback"


def test_healthy_candidate(system):
    controller, monitor = system

    for minute in range(5):
        send_window(monitor, minute)

    monitor.close_window()

    assert controller.mode == "canary"


def test_low_traffic_holds_release(system):
    controller, monitor = system

    for minute in range(5):
        send_window(
            monitor,
            minute,
            error=True,
            count=3,
        )

    monitor.close_window()

    assert controller.mode == "canary"
    assert monitor.history[-1]["decision"] == "hold"


def test_stable_errors_are_not_candidate_errors(system):
    controller, monitor = system

    for minute in range(3):
        send_window(
            monitor,
            minute,
            version="v1",
            error=True,
        )

    monitor.close_window()

    assert controller.mode == "canary"


def test_shadow_does_not_trigger_rollback():
    controller = RolloutController()
    controller.start_shadow()

    monitor = ReleaseMonitor(
        controller,
        Guardrails(min_requests=10),
    )

    for minute in range(3):
        send_window(
            monitor,
            minute,
            error=True,
        )

    monitor.close_window()

    assert controller.mode == "shadow"


def test_queue_survives_rollback(system):
    controller, monitor = system

    queue = ReviewQueue(
        monthly_limit=3000,
        capacity=100,
    )

    queue.submit("order-1", 0.9, 0.5)

    before = queue.status()

    send_window(monitor, 0, error=True)
    send_window(monitor, 1, error=True)

    monitor.close_window()

    assert controller.mode == "rollback"
    assert queue.status() == before


def test_new_orders_after_rollback(system):
    controller, monitor = system

    send_window(monitor, 0, error=True)
    send_window(monitor, 1, error=True)

    monitor.close_window()

    assert all(
        controller.route(f"user-{i}") == "v1"
        for i in range(1000)
    )


def test_missing_window_breaks_streak(system):
    controller, monitor = system

    send_window(monitor, 0, error=True)
    send_window(monitor, 2, error=True)

    monitor.close_window()

    assert controller.mode == "canary"


def test_monitor_history(system):
    controller, monitor = system

    send_window(monitor, 0)
    send_window(monitor, 1)

    monitor.close_window()

    assert len(monitor.history) == 2

    assert monitor.history[0]["requests"] == 10
    assert monitor.history[0]["decision"] == "continue"
