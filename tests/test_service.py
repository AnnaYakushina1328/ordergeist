import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src.common import load_config
from src.models import (
    RuleModel,
    raw_scores,
    fit_calibrator,
)

from src.features import FEATURE_COLUMNS
from src.feature_store import LocalFeatureStore
from src.review_queue import ReviewQueue
from src.event_log import EventLog
from src.engine import OrderEngine
from src.service import create_app


@pytest.fixture
def engine():
    config = load_config()

    X = pd.DataFrame({
        "amount_rub": [1000] * 100,
        "account_age_days": [30] * 100,
        "payment_method": ["card"] * 100,
        "orders_last_hour": [0] * 100,
        "device_risk": np.linspace(0, 1, 100),
        "device_missing": [0] * 100,
    })

    y = (
        X["device_risk"] > 0.7
    ).astype(int)

    model = RuleModel().fit(X, y)

    calibrator = fit_calibrator(
        raw_scores(model, X),
        y,
    )

    bundle = {
        "name": "rule",
        "version": "test-v1",
        "model": model,
        "calibrator": calibrator,
        "features": FEATURE_COLUMNS,
        "threshold": 0.0,
    }

    store = LocalFeatureStore()

    store.put("user-1", {
        "orders_last_hour": 2,
        "device_risk": 0.9,
    })

    return OrderEngine(
        bundle=bundle,
        store=store,

        queue=ReviewQueue(
            monthly_limit=3,
            capacity=2,
        ),

        event_log=EventLog(),
        config=config,
    )


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine)) as client:
        yield client


def order(number=1, user="user-1"):
    return {
        "order_id": str(number),
        "user_id": user,
        "amount_rub": 5000,
        "account_age_days": 10,
        "payment_method": "card",
    }


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_readiness(client):
    assert client.get("/ready").status_code == 200


def test_readiness_failure(client, engine):
    engine.store.fail = True

    assert client.get("/ready").status_code == 503


def test_model_version(client):
    response = client.get("/model").json()

    assert response["version"] == "test-v1"
    assert response["features"] == FEATURE_COLUMNS


def test_valid_prediction(client):
    response = client.post(
        "/predict",
        json=order(),
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["probability"] <= 1
    assert result["model_version"] == "test-v1"
    assert result["action"] == "manual_review"
    assert not result["fallback"]


def test_unknown_payment(client):
    payload = order()
    payload["payment_method"] = "new_payment"

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 200
    assert not response.json()["fallback"]


def test_missing_required_field(client):
    payload = order()
    del payload["amount_rub"]

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 422


def test_invalid_amount(client):
    payload = order()
    payload["amount_rub"] = -100

    assert client.post(
        "/predict",
        json=payload,
    ).status_code == 422


def test_extra_feature_rejected(client):
    payload = order()
    payload["device_risk"] = 0.0

    assert client.post(
        "/predict",
        json=payload,
    ).status_code == 422


def test_unknown_user(client):
    result = client.post(
        "/predict",
        json=order(user="unknown"),
    ).json()

    assert result["device_missing"]
    assert not result["fallback"]


def test_feature_timeout(client, engine):
    engine.store.delay_seconds = 0.2

    result = client.post(
        "/predict",
        json=order(),
    ).json()

    assert result["fallback"]
    assert result["reason"] == "feature_timeout"
    assert result["action"] == "allow"
    assert result["probability"] is None
    assert result["budget_remaining"] == 3


def test_feature_failure(client, engine):
    engine.store.fail = True

    result = client.post(
        "/predict",
        json=order(),
    ).json()

    assert result["fallback"]
    assert result["reason"] == "feature_error"


def test_prediction_failure(client, engine):
    engine.bundle["model"] = None

    result = client.post(
        "/predict",
        json=order(),
    ).json()

    assert result["fallback"]
    assert result["reason"] == "prediction_error"


def test_queue_capacity(client):
    for i in range(2):
        result = client.post(
            "/predict",
            json=order(i),
        ).json()

        assert result["action"] == "manual_review"

    result = client.post(
        "/predict",
        json=order(3),
    ).json()

    assert result["action"] == "allow"
    assert result["reason"] == "queue_full"
    assert result["budget_remaining"] == 1


def test_complete_review(client):
    client.post("/predict", json=order())

    response = client.post(
        "/reviews/complete"
    ).json()

    assert response["completed"]

    queue = client.get("/metrics").json()["queue"]

    assert queue["queue_size"] == 0
    assert queue["remaining"] == 2


def test_monthly_budget(client):
    for i in range(3):
        client.post(
            "/predict",
            json=order(i),
        )

        client.post("/reviews/complete")

    result = client.post(
        "/predict",
        json=order(4),
    ).json()

    assert result["reason"] == "budget_exhausted"
    assert result["budget_remaining"] == 0


def test_duplicate_order(client):
    first = client.post(
        "/predict",
        json=order(),
    ).json()

    second = client.post(
        "/predict",
        json=order(),
    ).json()

    assert first == second

    queue = client.get("/metrics").json()["queue"]

    assert queue["used"] == 1


def test_conflicting_order(client):
    client.post("/predict", json=order())

    payload = order()
    payload["amount_rub"] = 10000

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 409


def test_request_field_order(client):
    payload = order()

    first = client.post(
        "/predict",
        json=payload,
    ).json()

    reversed_payload = dict(
        reversed(list(payload.items()))
    )

    second = client.post(
        "/predict",
        json=reversed_payload,
    ).json()

    assert first == second


def test_metrics(client, engine):
    client.post("/predict", json=order(1))

    engine.store.fail = True

    client.post("/predict", json=order(2))

    metrics = client.get(
        "/metrics"
    ).json()["service"]

    assert metrics["requests"] == 2
    assert metrics["fallback_rate"] == 0.5
    assert metrics["p95_ms"] >= 0


def test_empty_queue(client):
    response = client.post(
        "/reviews/complete"
    ).json()

    assert not response["completed"]
