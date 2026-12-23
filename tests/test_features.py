import numpy as np
import pandas as pd
import pytest

from src.features import (
    FEATURE_COLUMNS,
    build_features,
    make_splits,
)

from src.common import load_config
from data.generate import generate


def make_order(
    order_id,
    time,
    arrival=None,
    user=1,
):
    return {
        "order_id": order_id,
        "user_id": user,
        "event_time": time,
        "decision_time": time,
        "arrival_time": arrival or time,
        "amount_rub": 5000,
        "account_age_days": 10,
        "payment_method": "card",
        "month": 0,
    }


def make_device(
    event_id,
    time,
    arrival,
    risk,
    user=1,
):
    return {
        "device_event_id": event_id,
        "user_id": user,
        "event_time": time,
        "arrival_time": arrival,
        "device_risk": risk,
    }


def empty_devices():
    return pd.DataFrame(
        columns=[
            "device_event_id",
            "user_id",
            "event_time",
            "arrival_time",
            "device_risk",
        ]
    )


def test_current_order_not_counted():
    orders = pd.DataFrame([
        make_order(1, "2026-01-01 10:00:00"),
    ])

    result = build_features(
        orders,
        empty_devices(),
    )

    assert result.iloc[0]["orders_last_hour"] == 0


def test_previous_order_counted():
    orders = pd.DataFrame([
        make_order(1, "2026-01-01 09:30:00"),
        make_order(2, "2026-01-01 10:00:00"),
    ])

    result = build_features(
        orders,
        empty_devices(),
    )

    assert result["orders_last_hour"].tolist() == [0, 1]


def test_late_order_not_counted():
    orders = pd.DataFrame([
        make_order(
            1,
            "2026-01-01 09:50:00",
            "2026-01-01 10:15:00",
        ),
        make_order(2, "2026-01-01 10:00:00"),
        make_order(3, "2026-01-01 10:20:00"),
    ])

    result = build_features(
        orders,
        empty_devices(),
    )

    assert result["orders_last_hour"].tolist() == [
        0, 0, 2
    ]


def test_hour_boundary():
    orders = pd.DataFrame([
        make_order(1, "2026-01-01 08:59:59"),
        make_order(2, "2026-01-01 09:00:00"),
        make_order(3, "2026-01-01 10:00:00"),
    ])

    result = build_features(
        orders,
        empty_devices(),
    )

    assert result.iloc[2]["orders_last_hour"] == 1


def test_equal_timestamps():
    orders = pd.DataFrame([
        make_order(1, "2026-01-01 10:00:00"),
        make_order(2, "2026-01-01 10:00:00"),
    ])

    result = build_features(
        orders,
        empty_devices(),
    )

    assert result["orders_last_hour"].tolist() == [0, 0]


def test_users_are_isolated():
    orders = pd.DataFrame([
        make_order(
            1,
            "2026-01-01 09:30:00",
            user=1,
        ),
        make_order(
            2,
            "2026-01-01 10:00:00",
            user=2,
        ),
    ])

    result = build_features(
        orders,
        empty_devices(),
    )

    assert result.iloc[1]["orders_last_hour"] == 0


def test_late_device_event():
    orders = pd.DataFrame([
        make_order(1, "2026-01-01 10:00:00"),
    ])

    devices = pd.DataFrame([
        make_device(
            1,
            "2026-01-01 09:30:00",
            "2026-01-01 09:35:00",
            0.2,
        ),
        make_device(
            2,
            "2026-01-01 09:55:00",
            "2026-01-01 10:05:00",
            0.9,
        ),
    ])

    result = build_features(orders, devices)

    assert result.iloc[0]["device_risk"] == 0.2


def test_future_device_event():
    orders = pd.DataFrame([
        make_order(1, "2026-01-01 10:00:00"),
    ])

    devices = pd.DataFrame([
        make_device(
            1,
            "2026-01-01 10:01:00",
            "2026-01-01 10:02:00",
            0.9,
        ),
    ])

    result = build_features(orders, devices)

    assert np.isnan(result.iloc[0]["device_risk"])
    assert result.iloc[0]["device_missing"] == 1


def test_old_event_does_not_replace_new_event():
    orders = pd.DataFrame([
        make_order(1, "2026-01-01 10:00:00"),
    ])

    devices = pd.DataFrame([
        make_device(
            1,
            "2026-01-01 09:50:00",
            "2026-01-01 09:51:00",
            0.8,
        ),
        make_device(
            2,
            "2026-01-01 09:20:00",
            "2026-01-01 09:59:00",
            0.1,
        ),
    ])

    result = build_features(orders, devices)

    assert result.iloc[0]["device_risk"] == 0.8


def test_missing_device():
    orders = pd.DataFrame([
        make_order(1, "2026-01-01 10:00:00"),
    ])

    result = build_features(
        orders,
        empty_devices(),
    )

    assert np.isnan(result.iloc[0]["device_risk"])
    assert result.iloc[0]["device_missing"] == 1


def test_late_event_does_not_change_history():
    orders = pd.DataFrame([
        make_order(1, "2026-01-01 10:00:00"),
    ])

    devices = pd.DataFrame([
        make_device(
            1,
            "2026-01-01 09:40:00",
            "2026-01-01 09:45:00",
            0.3,
        ),
    ])

    before = build_features(orders, devices)

    extra_order = pd.DataFrame([
        make_order(
            2,
            "2026-01-01 09:55:00",
            "2026-01-01 10:30:00",
        ),
    ])

    extra_device = pd.DataFrame([
        make_device(
            2,
            "2026-01-01 09:59:00",
            "2026-01-01 10:30:00",
            0.99,
        ),
    ])

    after = build_features(
        pd.concat(
            [orders, extra_order],
            ignore_index=True,
        ),
        pd.concat(
            [devices, extra_device],
            ignore_index=True,
        ),
    )

    after = after.loc[
        after["order_id"] == 1
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        before,
        after,
    )


@pytest.fixture(scope="module")
def prepared():
    config = load_config()

    orders, devices, labels, _, _ = generate(
        config,
        quick=True,
    )

    features = build_features(orders, devices)

    splits, stats = make_splits(
        features,
        labels,
        config,
    )

    return features, splits, stats


def test_no_hidden_features(prepared):
    features, _, _ = prepared

    assert set(FEATURE_COLUMNS) <= set(features.columns)

    forbidden = {
        "is_fraud",
        "true_frequency",
        "true_device_risk",
        "true_fraud_probability",
        "label_ready_time",
    }

    assert not forbidden.intersection(features.columns)


def test_mature_labels_only(prepared):
    _, splits, stats = prepared

    for name in ("train", "validation", "test"):
        frame = splits[name]

        cutoff = pd.Timestamp(
            stats[name]["label_cutoff"]
        )

        assert (
            frame["label_ready_time"] <= cutoff
        ).all()

        assert frame["is_fraud"].notna().all()

        assert stats[name]["excluded_rows"] > 0


def test_splits_do_not_overlap(prepared):
    _, splits, _ = prepared

    seen = set()

    for name in (
        "train",
        "validation",
        "test",
        "replay",
    ):
        ids = set(splits[name]["order_id"])

        assert not seen.intersection(ids)

        seen.update(ids)


def test_replay_preserves_immature_rows(prepared):
    _, splits, stats = prepared

    replay = splits["replay"]

    assert len(replay) == 10000

    assert replay["is_fraud"].isna().sum() == (
        stats["replay"]["immature_rows"]
    )

    assert replay["is_fraud"].isna().any()


def test_feature_values(prepared):
    features, _, _ = prepared

    assert (
        features["orders_last_hour"] >= 0
    ).all()

    known = features["device_risk"].notna()

    assert features.loc[
        known, "device_risk"
    ].between(0, 1).all()

    assert (
        features["device_missing"]
        == features["device_risk"].isna().astype(int)
    ).all()


def test_input_order_does_not_matter():
    orders = pd.DataFrame([
        make_order(1, "2026-01-01 09:30:00"),
        make_order(2, "2026-01-01 10:00:00"),
    ])

    first = build_features(
        orders,
        empty_devices(),
    )

    second = build_features(
        orders.iloc[::-1],
        empty_devices(),
    )

    pd.testing.assert_frame_equal(
        first.sort_values("order_id").reset_index(drop=True),
        second.sort_values("order_id").reset_index(drop=True),
    )
