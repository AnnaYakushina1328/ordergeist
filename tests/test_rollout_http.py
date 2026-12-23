import time

from fastapi.testclient import TestClient

from src.rollout_service import create_rollout_app


def test_http_monitor_collects_predictions():
    app = create_rollout_app()

    with TestClient(app) as client:
        assert client.post(
            "/rollout/shadow"
        ).status_code == 200

        assert client.post(
            "/rollout/canary?share=0.1"
        ).status_code == 200

        user_id = next(
            f"user-{i}"
            for i in range(1000)
            if client.get(
                f"/rollout/assignment/user-{i}"
            ).json()["version"] == "v2"
        )

        response = client.post(
            "/predict",
            json={
                "order_id": "http-monitor-001",
                "user_id": user_id,
                "amount_rub": 15000,
                "account_age_days": 3,
                "payment_method": "card",
            },
        )

        assert response.status_code == 200
        assert response.json()["model_version"] == "v2"

        status = client.get(
            "/rollout/guardrails"
        ).json()

        assert status["pending_requests"] == 1


def test_http_validation_error_is_not_counted():
    app = create_rollout_app()

    with TestClient(app) as client:
        client.post("/rollout/shadow")
        client.post("/rollout/canary?share=0.1")

        response = client.post(
            "/predict",
            json={"user_id": "user-4"},
        )

        assert response.status_code == 422

        status = client.get(
            "/rollout/guardrails"
        ).json()

        assert status["pending_requests"] == 0


def test_http_automatic_rollback(monkeypatch):
    app = create_rollout_app()

    monitor = app.state.release_monitor

    # Уменьшаем объём окна только для теста.
    monitor.guardrails.min_requests = 3

    clock = [0.0]

    monkeypatch.setattr(
        time, "time", lambda: clock[0]
    )

    with TestClient(app) as client:
        client.post("/rollout/shadow")
        client.post("/rollout/canary?share=0.1")

        user_id = next(
            f"user-{i}"
            for i in range(1000)
            if client.get(
                f"/rollout/assignment/user-{i}"
            ).json()["version"] == "v2"
        )

        engine = app.state.engine

        def fail(*args, **kwargs):
            raise RuntimeError(
                "Искусственная ошибка кандидата"
            )

        monkeypatch.setattr(
            engine.version_predictors["v2"],
            "predict",
            fail,
        )

        def send(order_id):
            return client.post(
                "/predict",
                json={
                    "order_id": order_id,
                    "user_id": user_id,
                    "amount_rub": 15000,
                    "account_age_days": 3,
                    "payment_method": "card",
                },
            )

        for minute in range(2):
            clock[0] = minute * 60 + 1

            for i in range(3):
                response = send(
                    f"incident-{minute}-{i}"
                )

                assert response.status_code == 200
                assert response.json()["fallback"]

        clock[0] = 121

        send("close-second-window")

        status = client.get(
            "/rollout/status"
        ).json()

        assert status["mode"] == "rollback"

        recovered = send("recovered-order")

        assert recovered.status_code == 200
        assert recovered.json()["model_version"] == "v1"
        assert not recovered.json()["fallback"]
