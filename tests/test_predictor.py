import pytest

from src.predictor import Predictor
from src.schemas import OrderRequest, FeatureSnapshot


@pytest.fixture
def order():
    return OrderRequest(
        order_id="order-1",
        user_id="user-1",
        amount_rub=5000,
        account_age_days=30,
        payment_method="card",
    )


@pytest.fixture
def snapshot():
    return FeatureSnapshot(
        orders_last_hour=2,
        device_risk=0.8,
    )


@pytest.fixture
def fake_model(monkeypatch):
    def predict(bundle, frame):
        row = frame.iloc[0]

        risk = row["device_risk"]

        if row["device_missing"]:
            risk = 0.0

        return [
            float(risk) * bundle["factor"]
        ]

    monkeypatch.setattr(
        "src.predictor.predict_probability",
        predict,
    )


def test_same_probability(
    order, snapshot, fake_model
):
    bundle = {"factor": 0.1}

    baseline = Predictor(bundle, 0)
    optimized = Predictor(bundle, 16)

    assert baseline.predict(
        order, snapshot
    ) == optimized.predict(
        order, snapshot
    )


def test_cache_hit(
    order, snapshot, fake_model
):
    predictor = Predictor(
        {"factor": 0.1}, 16
    )

    predictor.predict(order, snapshot)
    predictor.predict(order, snapshot)

    assert predictor.stats()["hits"] == 1
    assert predictor.stats()["misses"] == 1


def test_changed_features(
    order, snapshot, fake_model
):
    predictor = Predictor(
        {"factor": 0.1}, 16
    )

    first = predictor.predict(
        order, snapshot
    )

    changed = snapshot.model_copy(
        update={"device_risk": 0.2}
    )

    second = predictor.predict(
        order, changed
    )

    assert first != second
    assert predictor.stats()["misses"] == 2


def test_missing_device(
    order, fake_model
):
    predictor = Predictor(
        {"factor": 0.1}, 16
    )

    snapshot = FeatureSnapshot(
        orders_last_hour=0,
        device_risk=None,
    )

    first = predictor.predict(
        order, snapshot
    )

    second = predictor.predict(
        order, snapshot
    )

    assert first == second
    assert predictor.stats()["hits"] == 1


def test_cache_capacity(
    order, snapshot, fake_model
):
    predictor = Predictor(
        {"factor": 0.1}, 4
    )

    for i in range(20):
        changed = order.model_copy(
            update={"amount_rub": 1000 + i}
        )

        predictor.predict(
            changed, snapshot
        )

    assert predictor.stats()["size"] == 4


def test_clear_on_model_change(
    order, snapshot, fake_model
):
    predictor = Predictor(
        {"factor": 0.1}, 16
    )

    first = predictor.predict(
        order, snapshot
    )

    predictor.replace_bundle(
        {"factor": 0.2}
    )

    assert predictor.stats()["size"] == 0

    second = predictor.predict(
        order, snapshot
    )

    assert second != first


def test_disabled_cache(
    order, snapshot, fake_model
):
    predictor = Predictor(
        {"factor": 0.1}, 0
    )

    predictor.predict(order, snapshot)
    predictor.predict(order, snapshot)

    assert predictor.stats()["size"] == 0
    assert predictor.stats()["hits"] == 0
