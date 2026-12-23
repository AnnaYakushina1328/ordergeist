import numpy as np
import pandas as pd
import pytest

from data.generate import generate
from src.common import load_config


@pytest.fixture(scope="module")
def dataset():
    return generate(load_config(), quick=True)


def test_order_count(dataset):
    orders, _, _, _, _ = dataset

    assert len(orders) == 50000
    assert orders["order_id"].is_unique


def test_monthly_volume(dataset):
    orders, _, _, _, _ = dataset

    assert orders.groupby("month").size().tolist() == [
        10000
    ] * 5


def test_reproducibility(dataset):
    second = generate(load_config(), quick=True)

    for first_frame, second_frame in zip(
        dataset[:4],
        second[:4],
    ):
        pd.testing.assert_frame_equal(
            first_frame,
            second_frame,
        )


def test_label_delay(dataset):
    _, _, labels, _, _ = dataset

    delay = (
        labels["label_ready_time"] - labels["event_time"]
    )

    assert (delay == pd.Timedelta(days=7)).all()


def test_expected_fraud_rate(dataset):
    _, _, _, _, summary = dataset

    assert np.isclose(
        summary["expected_train_fraud_rate"],
        0.005,
        atol=1e-10,
    )


def test_valid_values(dataset):
    orders, devices, labels, _, _ = dataset

    assert orders["amount_rub"].between(
        100, 150000
    ).all()

    assert (orders["account_age_days"] >= 0).all()

    assert devices["device_risk"].between(0, 1).all()

    assert set(labels["is_fraud"].unique()) <= {0, 1}


def test_event_arrival(dataset):
    orders, devices, _, _, _ = dataset

    for frame in (orders, devices):
        assert (
            frame["arrival_time"] >= frame["event_time"]
        ).all()


def test_hidden_fields_are_separate(dataset):
    orders, devices, labels, oracle, _ = dataset

    hidden = set(oracle.columns) - {"order_id"}

    for frame in (orders, devices, labels):
        assert not hidden.intersection(frame.columns)

    assert "is_fraud" not in orders.columns


def test_drift_exists(dataset):
    orders, _, _, oracle, _ = dataset

    previous = orders["month"] == 3
    replay = orders["month"] == 4

    assert (
        orders.loc[replay, "amount_rub"].mean()
        > orders.loc[previous, "amount_rub"].mean()
    )

    assert (
        oracle.loc[replay, "true_device_risk"].mean()
        > oracle.loc[previous, "true_device_risk"].mean()
    )
